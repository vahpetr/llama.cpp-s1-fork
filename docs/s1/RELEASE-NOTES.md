# Release notes

## v88

This release adds [Qwen4 Vision](../../deploy/rad1/README.md#qwen4-vision)
to the direct RAD1 server on Radeon 8060S (gfx1151). The Linux amd64
image has two versioned tags, `v88` and `v88k`, for the same build.
Model files are separate. Existing GGUF and RAD1 text executables are
inherited from [v86](#v86).

* Run `/opt/rad1/serve qwen4`. Image input is enabled for all six RAD1
  model names. Qwen4, Flash-Next, Muse and Hy4.1 also support video
  with their matching checkpoints. The standard Qwen4
  profile keeps two slots, MTP2 and static KV. The optional
  [KV allocator](KNOBS.md#rad1-kv-preallocation) starts with 8,192
  positions of page backing and can grow or return unused memory.
  Its full-window peak can reach the same size as static KV. The
  configured 1,048,576 positions are a capacity limit. Full-window
  accuracy and generation speed on real weights remain unverified.
* The GGUF Web UI now estimates the pending request again after
  compaction and retains unsent drafts and files on refusal. A known
  limit also applies to the first message. All 875 UI unit tests passed.
  Server-side prompt formatting can change the final token count.
* [RDNA build instructions](../../vendor/radiance-rdna/README.md)
  cover additional HIP targets. The packaged Vision path targets
  gfx1151. Other architectures have no full-model validation here.

For Qwen4 we exercised three concurrent text requests with one, two
and three slots and staged KV allocation. Each configuration completed
all seven groups. This used the same Qwen4 binaries and YAML as the
release, before adding the other model families to the launcher.
The test checked completion, without grading answer quality.

On CPU the bundled server loaded a local LFM2-350M Q4_0 GGUF, returned
the packaged index page byte for byte and generated four tokens.
This checks the local HTTP route and static asset selection. It does
not exercise a browser or Vulkan inference.

Check the [build and verification instructions](../../deploy/image/README.md#build-and-verify-v88).
Keep the previous image and profile, use a fresh directory for GGUF
slots and let active requests finish before switching. To roll back,
restore the previous image, launch options and matching slot directory.

## v86

The Linux amd64 profiles use `v86` on gfx1151 and `v86k` for the
Radeon 780M hands. Both Docker Hub tags resolve to
`docker.io/vahpetr/llama-cpp-s1-fork:v86@sha256:bdd1492aa7fe1747fec592a3719ce64e9e979ea92d46af25f27c3ec1a5d36c60`.

The [image recipe](../../deploy/image/README.md#build-and-verify-v86)
retains the pinned [v84-long-r1](#v84-long-r1) base and places the
fork's text engine and matching GGML binaries under `/opt/rad1`.
The [build receipt](../../deploy/image/runtime-v86.json) records the
local OCI archive before registry compression. Its manifest digest
differs from the public one. The image configuration and all 28
uncompressed layer IDs match.

* [Direct text chat](../../deploy/rad1/README.md) runs one of six
  model families through `/opt/rad1/serve`. The usual launcher keeps
  v85 behavior. Choose `/opt/rad1/serve-history` explicitly to try
  [0628](KNOBS.md#rad1-chat-history) on nine profiles. The
  [paired timings](RAD1-BENCHMARKS.md#chat-parsing-on-the-cpu) cover
  host parsing only. The `mistral5-aligned` experiment remains separate.
* From source, libllama offers a [catalog API](KNOBS.md#rad1-catalog-api)
  and [vocabulary-only loading](KNOBS.md#rad1-vocabulary-only) for
  original RAD1 files. Full RAD1 generation still uses the separate
  engine. The packaged GGUF server retains its original libraries.
* [Mistral GGML checks](../../deploy/rad1/README.md#mistral-ggml-checks)
  cover ten fixed experts (`moe`) and per-token routing (`route`).
  On gfx1151 the v86 test executable and three GGML libraries in the
  v85 runtime matched all 12,288 [fixed-route](RAD1-BENCHMARKS.md#ten-mistral-experts-on-gfx1151)
  and 6,144 [per-token](RAD1-BENCHMARKS.md#per-token-mistral-routing)
  reference outputs. Both checks used real weights at batch sizes
  1 and 3. Keep the v86 GGML libraries together. The appended operation
  IDs require matching backends.

[Upgrade](DEPLOY.md#4-upgrading) only after requests finish. Preserve
the [v85 image](#v85), checkout, profile settings and slots for
[rollback](DEPLOY.md#5-rollback). Create fresh `v86/` GGUF directories.
`setup-brain.sh` still starts the multimedia gateway by default.
The direct text profiles run independently on port 18081.

## v85

Both Linux amd64 tags `v85` and `v85k` on Docker Hub resolve to
`docker.io/vahpetr/llama-cpp-s1-fork:v85@sha256:3c927b08392cd36e59a958338e08c63b7f4b13acbadbe2a3bfb8b37397d73cc0`.

The image extends [v84-long-r1](#v84-long-r1) with
[`/opt/rad1`](../../deploy/rad1/README.md). The default setup launches
Qwen3.8 Flash-Next via the existing 1M gateway. The Vulkan servers, media
routes and legacy plugin mounts retain their original paths. Start GGUF
profiles with fresh `v85/` slot directories. Keep the old image, checkout
and slot files for [rollback](DEPLOY.md#5-rollback).

* The new text driver and server use the 0613 IQR correction, the 0619–0621
  engine and plugins, and the 0624 numeric prompt changes. The independent
  0611–0618 catalog, CPU, HIP and tokenizer diagnostics remain in source.
* The 0622 and 0623 CPU and HIP tests build a GGML projection and a selected
  Mistral 5 Nano expert from real RAD1 weights. Full generation still runs
  through the isolated Radiance engine.
* Only `mistral5-aligned` includes the 0625 checkpoint experiment.
  Its output can diverge. See [profile limits](../../deploy/rad1/README.md)
  before comparing the two Mistral builds.

The ordinary GGUF server passed a CPU smoke test of `/health` and
`/completion`. In Docker on gfx1151, the GGML checks matched the scalar
reference on 38,912 projection outputs, 327,680 expert intermediates and
30,720 final expert outputs. These checks used real Mistral weights and
the bundled HIP libraries. Full Mistral serving in Docker remains untested.

The [source recipe](../../deploy/image/README.md) includes the
[license and attribution information](../../vendor/radiance/IMPORT.md).
No model weights are distributed.

## v84-long-r1

The Linux amd64 image on Docker Hub is
`docker.io/vahpetr/llama-cpp-s1-fork:v84-long-r1@sha256:9be1a1ef6cb84c95bed3d5dbdd880860aafcbb37fd8689a17f0daf2cb29d7aca`.

The default [1M profile](../../deploy/radiance/README.md) adds one exact
YAML hash to the gateway allowlist. On an AMD Radeon 8060S host with
108 GiB of GTT the 88 GiB planner setting leaves 20 GiB reserved by
the engine. The measured plan used 62.01 GiB for weights and 14.24 GiB
for KV. A competing memory load may still prevent startup. Keep the
[previous tag](#v84) and its matching configuration for rollback.
The 262,144-token selection still uses the original v84 image.

The [fine-tail experiment](../../deploy/radiance/qwen38-tail/README.md)
cut median time to first content from 223 to 101 ms on 20 warm repeats
of a 2,432-token input. The output hashes differed in all ten cold
comparisons. The shipped image keeps the original Radiance executable.
Neither the tail experiment nor the separate Hy4.1 binaries are part of
the default launch.

The [Hy4.1 Flash T2 experiment](../../deploy/radiance/experimental/README.md)
adds sources, probes, checksums and isolated launch instructions for
Radiance 2.14.0 on gfx1151. The published v84 images and tag
`s1-public-b11481-c3d4259` are unchanged. No model or binary is included.

## v84

`deploy/s1/setup-brain.sh` defaults to **Qwen3.8 Flash-Next Uncensored
Radiance 1M**. Select `BRAIN_CTX=256k` for 262,144 native positions,
or `BRAIN_MODEL=qwen38` to keep using Vulkan GGUF. The default image
entry point stays unchanged. Stop the previous GPU server first.

| Linux amd64 image on Docker Hub | Manifest digest |
|---|---|
| `vahpetr/llama-cpp-s1-fork:v84` and `:v84k` | `sha256:4dd83ddc445760a086a93d9121d731dac4954f2515729ed2631d670606673c4c` |
| `vahpetr/llama-cpp-s1-fork:v84-long` | `sha256:0e99d22e9c802b5ea4bea7eae4241ada3a0089f9fffe8071d414f553ebc14fd9` |

These images include the v82 main server, independent v81 DeepSeek
server and [v83 Hy4.1 GGUF server with DFly](../../deploy/hy41/README.md).
The [Radiance profiles](../../deploy/radiance/README.md) are separate,
without access to host tools or llama.cpp slot files. The long image
extends deadlines for approved Qwen chat configurations. Use a new
`v84/` directory for GGUF and keep v81 or local v82 data for rollback.
The historical v82 and v83 image tags were local.

## v83

The [independent branch](https://github.com/vahpetr/llama.cpp-s1-fork/tree/dca54bdf2cb897160df61357ebc66e8c5559d03b)
adds greedy DFly to e73911744. The 32K IQ4_XS example uses a 1,024-token
microbatch. The Q3_K_M 1M example passed allocation with an 8K retrieval
test. It has no measurement of a full 1M prompt.

## v82

**Automatic recovery after a sparse KV refusal (release candidate)**

The main server in the measured Linux amd64 build reports `b11402-ffb9df672-s1-v82`.
Patch 0601 extends the [v81 public checkout](https://github.com/vahpetr/llama.cpp-s1-fork/commit/9801101cb428df50ffd771d73ded45ca7ec00be4).
The separate DeepSeek server and CPU backends come from [v81](#v81).
**Availability is local only.** The [source build](../../deploy/image/README.md) produces a separate
`ffb9df672-s1-v82-source` build with its own WebUI and revision metadata.
Use fresh `v82/` directories and
keep the previous checkout, image and slot files for [rollback](DEPLOY.md#5-rollback).

### What happens after a refusal

A prompt can fail its headroom check even with zero KV growth. For example, an
interrupted prefill can leave enough physical KV resident to block the next short
request. The server first releases unused disk-cache staging and other optional
state, then retries three times at 100 ms intervals. If the prompt fits, the
normal prefix and checkpoint reuse rules still apply.

If those retries fail, a single-slot server can try one more recovery for an
ordinary text completion. It checks that the idle slot still belongs to the
interrupted request. A live or pinned slot, conflicting operations or a cancelled
request prevent eviction. The fallback excludes media, LoRA, child or grouped
requests, tool confirmation and the separate RAM prompt cache.

Only a smaller physical KV allocation can justify a release. The projection
counts the old pages once, charges the full cold bind and allows for temporary
storage, including measured checkpoint size where available. Host and GTT limits
apply independently to the shared pool. The server validates the sampler before
release, unbinds the pages, clears the associated prompt and speculative state,
then checks actual memory again. A successful replacement starts with a cold
prefill. Existing files on disk remain intact.

The request that hit the original memory limit still gets a refusal. A later
request can recover without a manual slot erase. If the recheck fails, the new
request also receives HTTP 503. See [the existing client guidance](#v80) for
handling interrupted streams. Low swap, PSI pressure, missing telemetry and
allocator failures cannot justify eviction. Device-loss handling is unchanged.

### Diagnostics

Memory errors retain their existing HTTP status and add `reason=memory_unavailable`,
`stage` and `constraint`. The guard reports its actual sample, including
`resident_kv_mib`, `required_growth_mib` and `temporary_mib`. With valid memory
counters it also reports `available_mib` and `reserve_mib`. The field
`deficit_mib` is null when no byte deficit is known. A failed recovery includes
the previous sample under `before` and distinguishes `release_failed` from
`recheck_failed`. The separate GTT admission timeout identifies its own gate.

On servers with metrics enabled, `/metrics` exposes the following counters.

| Counter | Meaning |
|---|---|
| `llamacpp:sparse_kv_refusals_total{stage,constraint}` | Terminal refusals by stage and cause, excluding retry probes |
| `llamacpp:sparse_kv_reclaim_attempts_total` | Attempts to unbind the interrupted slot |
| `llamacpp:sparse_kv_reclaim_admitted_total` | New requests admitted after release and recheck |
| `llamacpp:sparse_kv_reclaimed_bytes_total` | Physical KV bytes unbound |
| `llamacpp:sparse_kv_staging_released_bytes_total` | Unused staging capacity released under pressure |

The four stages are `admission`, `prefill`, `decode` and `restore`. The causes are
`MemAvailable`, `FREEPLUS`, `SwapFree`, `GTT`, `PSI`, `allocator` and `telemetry`.

### Validation scope

The candidate passed 16 CPU tests and a Muse architecture check. The image
checks covered dynamic linking, both server versions and 38 inherited files.
A CPU HTTP test with simulated memory pressure reproduced a live 503 followed
by two successful short requests. Invalid samplers failed before any release.

### Paired Vulkan checks

The comparison used one local v81 and v82 run per model on a Radeon 8060S
with RADV, 128 GB of shared memory and one slot configured for 1,048,576
positions. The v81 package still runs the v80 main server. Each run used a
fresh cache and synthetic input. All three models completed a five-step
conversation with two simulated lookups. The responses, tool arguments and
stop reasons matched between builds. Qwen3.8 also matched on an image request.

Each run saved 2,079 positions, processed 512 more and generated 64 tokens.
Restoring the snapshot and repeating the continuation gave the same 64 token
IDs and speculative trace as the live slot. Restoring into an occupied slot
returned HTTP 409. Save and restore times below are single observations.

| Model | Snapshot bytes | Save ms v81 / v82 | Restore ms v81 / v82 | Peak GTT MiB, both |
|---|---:|---:|---:|---:|
| Qwen3.8 Flash-Next | 271,421,664 | 41.149 / 42.813 | 47.768 / 47.448 | 96,037 |
| Qwen4, no draft | 157,874,696 | 26.875 / 25.649 | 18.921 / 19.107 | 36,017 |
| Muse Glimmer 1.5, DFlash | 369,546,748 | 66.678 / 68.659 | 80.481 / 80.509 | 35,009 |

### Qwen3.8 context growth and branching

Both runs used Q8_0 keys and values, sparse KV, QSA from 65,536 positions,
MTP with up to five draft tokens and an 8,192 MiB host reserve. The
[measured draft head](WEIGHTS.md) has 65,536 output rows. The public setup
downloads a full-vocabulary head, so its decode speed can differ.

The table gives server-reported tokens per second for newly processed
positions and for generation. Each request generated 32 tokens at temperature
zero. The 128-token row gives medians of three cold requests. The 32,768-token
request started a new prompt. Each subsequent row is one continuation or
branch. The KV column shows physical allocation after generation.

| Input | Reused | Processed | Prefill v81 / v82 | Decode v81 / v82 | KV MiB, both |
|---:|---:|---:|---:|---:|---:|
| 128 | 0 | 128 | 335.248 / 335.219 | 79.000 / 78.340 | 102 |
| 32,768 | 0 | 32,768 | 670.698 / 672.587 | 60.735 / 60.631 | 510 |
| 131,072 | 32,799 | 98,273 | 599.512 / 599.979 | 46.975 / 47.063 | 1,734 |
| 224,881 | 131,103 | 93,778 | 748.578 / 748.546 | 52.877 / 53.300 | 2,856 |
| 262,144 | 224,912 | 37,232 | 731.375 / 733.326 | 64.557 / 65.350 | 3,366 |
| 319,012 | 262,175 | 56,837 | 725.382 / 727.334 | 65.811 / 65.457 | 3,978 |
| 344,293 | 319,043 | 25,250 | 711.334 / 713.985 | 65.571 / 65.874 | 4,386 |
| 346,099 | 222,833 | 123,266 | 726.132 / 728.203 | 64.378 / 64.583 | 4,386 |

The last prompt shared 225,907 token IDs with a 344,324-position slot.
Both builds restored position 222,833 and replayed 3,074 matched tokens.
Physical KV shrank from 4,386 to 2,856 MiB before growing to 4,386 MiB
again. A short replacement succeeded and its continuation reused 159 positions.
Both builds retained five deep checkpoints and committed saves at 346,130
and 4,127 positions. Across all 13 measured text requests, including the
short controls, all 416 generated IDs, stop reasons and draft traces matched.

**Limits of the comparison.** The differences in the table fall within the
historical timing variation of about ±1.5%. A single pair cannot establish a
speed change or general generation quality. Minimum available RAM was 11,054
MiB on v81 and 11,704 MiB on v82. Neither run hit a live memory refusal.
The GPU tests exercised normal cache reuse and replacement. The CPU test
above exercised emergency recovery under simulated pressure. Two preliminary
v81 runs were excluded. One tripped the startup pressure guard and the other
restored a different checkpoint and failed the shutdown log check.

The deepest slot held 346,130 positions. The tests did not fill the configured
1M window. Qwen4 and Muse had short checks only. The 524k and Radeon 780M
profiles, the separate DeepSeek engine with weights and the public source
rebuild were outside this GPU comparison.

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
