# llama.cpp for Strix Halo

## v88 · Images and video with RAD1

Use the [same model names](deploy/rad1/README.md#qwen4-vision) for text and
images on Radeon 8060S (gfx1151). Qwen4, Flash-Next, Muse and Hy4.1 also
support video input with the matching checkpoints. Qwen4 lets you [choose
concurrency](deploy/rad1/README.md#choosing-concurrency) and opt into
[gradual KV allocation](docs/s1/KNOBS.md#rad1-kv-preallocation). Long
prompts still need room for growth.

The Linux amd64 images `vahpetr/llama-cpp-s1-fork:v88` and `:v88k`
contain the same programs. The default `/app/llama-server` runs Vulkan GGUF.
Its updated Web UI checks the available context before sending and checks
again after compaction. For the v86 text runtime, use
`/opt/rad1/text/serve`. The image contains no model weights.

[Release notes](docs/s1/RELEASE-NOTES.md#v88) · [Build and verify](deploy/image/README.md#build-and-verify-v88) · [Roll back](docs/s1/DEPLOY.md#5-rollback)

[RAD1 performance](#rad1-performance-on-gfx1151) · [RAD1 profiles](deploy/rad1/README.md#choose-a-profile) · [Vulkan and GGUF](#vulkan-and-gguf-alternatives) · [Benchmark details](docs/s1/RAD1-BENCHMARKS.md)

## RAD1 text and GGML on gfx1151

For text chat and tool calls, [choose a profile and a matching `.rad` file](deploy/rad1/README.md#choose-a-profile).
The fork's `/opt/rad1/serve` runs Qwen3.8 Flash-Next, Qwen4 35B A3B,
Muse Glimmer 1.5, Mistral 5 Nano, DeepSeek V4.1 Flash or Hy4.1 Flash.
It serves one checkpoint on `127.0.0.1:18081` using the fork's Radiance
engine with corrected IQR arithmetic. Applications authorize tool calls
and execute the tools themselves. The direct profiles have no gateway
fallback. The [v86 image](docs/s1/RELEASE-NOTES.md#v86) also includes
a command-line driver and separate GGML diagnostics. The Linux amd64
Docker Hub tags `v86` and `v86k` share this manifest digest
`sha256:bdd1492aa7fe1747fec592a3719ce64e9e979ea92d46af25f27c3ec1a5d36c60`.

The tested host has a Ryzen AI Max+ 395, Radeon 8060S (gfx1151), 128 GB
RAM, 108 GiB GTT, KFD and local NVMe storage. First [verify the file,
profile and memory budget](deploy/rad1/README.md#check-without-a-gpu).
With that environment, the render group and an idle GPU, start one text
server from the checkout root.

```bash
file=deploy/rad1/compose.yml
docker compose -f "$file" config --quiet
docker compose -f "$file" up -d --no-recreate --wait --wait-timeout 420
curl -q --noproxy '*' -fsS http://127.0.0.1:18081/v1/models
```

[Stop or change profiles](deploy/rad1/README.md#start-and-stop-one-text-server)
only after requests finish. The image's normal entry point stays
`/app/llama-server` for GGUF.

## What's new in v86

The [optional chat parser](docs/s1/KNOBS.md#rad1-chat-history) avoids a second
tokenization of the history when it can prove the split. At about 1.048 million
input tokens, median CPU time to parse a tool reply fell from 10.75 to 9.65 ms
on Flash-Next and from 12.51 to 11.32 ms on Qwen4. The [100 paired trials](docs/s1/RAD1-BENCHMARKS.md#chat-parsing-on-the-cpu)
measured parsing alone. To enable it use [`/opt/rad1/serve-history`](deploy/rad1/README.md#optional-chat-parser).
The standard text launcher retains the v85 parsing path.

Build libllama from source for the new APIs. The [catalog API](docs/s1/KNOBS.md#rad1-catalog-api) reads metadata,
vocabulary entries and bounded slices of the original RAD1 weight planes
for all six checkpoints without allocating a model on the GPU.

With [`vocab_only`](docs/s1/KNOBS.md#rad1-vocabulary-only), the model API
also exposes each tokenizer and its stored chat template. The six-file
comparison matched Radiance on 34,300 encodes and 137,200 decodes.

On the Radeon 8060S, the [ten-expert Mistral graph](docs/s1/RAD1-BENCHMARKS.md#ten-mistral-experts-on-gfx1151)
matched all 12,288 reference outputs with fixed expert IDs and synthetic
inputs. In a separate [per-token routing test](docs/s1/RAD1-BENCHMARKS.md#per-token-mistral-routing),
both CPU and gfx1151 HIP matched the reference on all 6,144 weighted
outputs from three real input states tested at two batch sizes. Full RAD1
decoding in `llama_decode` is still under development.

## RAD1 performance on gfx1151

These [December 2026 measurements](docs/s1/RAD1-BENCHMARKS.md) used the fork's
Radiance engine on the Radeon 8060S host, outside Docker. Time to first token (TTFT)
runs from receipt of a token-ID request to the first prediction, including
`[THINK]` on Mistral. Startup, tokenization, HTTP and display time are excluded.

### Short coding requests

Each range spans the medians for [two coding prompts](docs/s1/RAD1-BENCHMARKS.md#short-coding-requests),
with three timed runs per prompt, 1,487 input tokens and 64 predictions.
Cold TTFT, prefill and decode use an empty prefix cache on a loaded model.
Return TTFT uses 1,024 cached tokens, or 1,008 on Muse. Typical timing
noise on this host is about ±1.5%.

| Model and measured settings | Cold TTFT (ms) | Return TTFT (ms) | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|---:|---:|
| Qwen3.8 Flash-Next · adaptive MTP up to 5 | 1,081.9–1,082.9 | 449.2–449.5 | 1,374.2–1,375.4 | 73.86–90.86 |
| Mistral 5 Nano · MTP2 control | 1,019.9–1,030.6 | 423.7–424.3 | 1,443.1–1,458.2 | 55.68–55.83 |
| Qwen4 35B A3B · MTP2, disk n-grams | 523.6–523.9 | 212.4–213.6 | 2,842.2–2,843.5 | 101.03–105.53 |
| Muse Glimmer 1.5 · DFlash2, 15 proposals | 2,424.8–2,427.0 | 878.3–879.2 | 616.6–617.2 | 45.20–63.13 |

On the second prompt, Qwen4 produced different tokens from the original
engine, and Muse's cached output differed from its cold output. Mistral
used all 64 tokens for reasoning. See the separate [Mistral tool-call test](docs/s1/RAD1-BENCHMARKS.md#mistral-tool-calls).

### Flash-Next follow-ups from 256k to 1M

At 1M, the fork reached its first token in **350 ms after a simulated
tool result** and **385 ms after an edit**, down from 390 and 423 ms
with the original library. All 12 replies matched token for token.
The test showed no clear prefill or decode throughput gain.

![Mean TTFT for two cached Flash-Next follow-ups fell from 406.5 to 367.5 ms at 1M.](docs/s1/rad1-long-context.svg)

Each bar averages those two types of follow-up in [one growing session per profile](docs/s1/RAD1-BENCHMARKS.md#a-growing-flash-next-session).

### Short probes with SSD-backed experts

| Model and measured settings | Input → output tokens | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|---:|---:|
| DeepSeek V4.1 Flash 1214 · no draft | 22 → 4 | 4,863.1 | 4.52 | 5.86 |
| Hy4.1 Flash T2 · DFly2.1, 3 proposals | 42 → 12 | 10,880.9 | 3.86 | 6.35 |

Each [disk probe](docs/s1/RAD1-BENCHMARKS.md#disk-backed-experts) used a single
uncached request with an 8,192-token limit. Decode covered just 3 and 11
intervals respectively. Sustained throughput remains unmeasured.

### Separate multimedia gateway

For the existing WebUI and media API on `http://127.0.0.1:8000/`,
`deploy/s1/setup-brain.sh` explicitly starts the legacy Radiance
gateway. It defaults to Qwen3.8 Flash-Next Uncensored IQR V4 with
1,048,576 positions, YaRN ×4, INT8 KV, MTP5 and API ID `flashnext`.
The weights take 121.7 GB. Run this separately with the GPU free.

```bash
deploy/s1/setup-brain.sh --dry-run
deploy/s1/setup-brain.sh
```

[Weight and launch instructions](deploy/radiance/README.md) include all
seven gateway profiles, the smaller native 262,144-token alternative
and the [DeepSeek 1214 plug-in build](deploy/radiance/port/README.md).

## Vulkan and GGUF alternatives

For persistent slots, use `BRAIN_MODEL=qwen38 deploy/s1/setup-brain.sh`.
The main server in `v86` includes sparse KV recovery from v82.
The separate [Hy4.1 Flash server](deploy/hy41/README.md) includes the
v83 DFly path. The earlier DeepSeek server remains independent.

The [experimental Hy4.1 T2 profile](deploy/radiance/experimental/README.md)
uses a separately compiled [HIP plug-in](deploy/radiance/hy41-gfx1151/README.md)
on gfx1151. It runs offline using the upstream Radiance image, with no
published ports. The default gateway leaves that experiment disabled.

The GGUF Qwen3.8 profiles and the 780M hands publish port 8000 on `127.0.0.1`.
For a trusted LAN, set `LLAMA_S1_BIND` to the host's private IP before running setup.
The previous `0.0.0.0` binding exposes all interfaces, including privileged slot operations.
Keep those endpoints behind access controls. Use a fresh `slots/v86/` directory for this release
and keep your earlier checkout and slot files for [rollback](docs/s1/DEPLOY.md#5-rollback).
The 1M GGUF Flash-Next profile requires [sparse KV headroom](deploy/README.md#sparse-kv-on-the-1m-flash-next-profile)
including at least 8 GiB of available host memory after growth and 8 GiB of free swap.
Setup detects the GPU counter. Set `LLAMA_GTT_USED_PATH`
explicitly for direct Compose use.

| Model | Context | Setup |
|---|---:|---|
| Qwen3.8 Flash-Next Radiance IQR V4 (default) | 1,048,576 with YaRN | `deploy/s1/setup-brain.sh` |
| Qwen3.8 Flash-Next Radiance IQR V4 | 262,144 native | `BRAIN_CTX=256k deploy/s1/setup-brain.sh` |
| Qwen3.8-Flash-Next Uncensored i1-Q4_K_M | 1,048,576 with YaRN | `BRAIN_MODEL=qwen38 deploy/s1/setup-brain.sh` |
| Qwen3.8-Flash-Next Uncensored i1-Q4_K_M | 525,312 with YaRN | `BRAIN_CTX=524k deploy/s1/setup-brain.sh` |
| Qwen4-35B-A3B Q4_K_M (optional) | 1,048,576 native | `BRAIN_MODEL=qwen4 deploy/s1/setup-brain.sh` |
| Muse Glimmer 1.5 30B INT4 (optional) | 1,048,576 | [Local weights and Compose](deploy/README.md#muse-glimmer-15-30b) |

The v82 engine builds on the [v80 engine](https://github.com/vahpetr/llama.cpp-s1-fork/commit/9ee5586717d7d7e971a58291ebb73b4a75faaccf)
and supports atomic restore into an empty slot, structured chat with literal media markers, and optional
sparse KV allocation. The 1M GGUF Flash-Next profile allocates target KV in 8,192-token steps.
Both GGUF Flash-Next profiles use the Flash-Next template and MTP head. Qwen4 uses its embedded
template and defaults to vision on and MTP off. Muse uses host DFlash2 and stores the local
attention rings with a manual slot save. The 780M hands use `:v86k`.

[Deployment and rollback](docs/s1/DEPLOY.md) · [Release notes](docs/s1/RELEASE-NOTES.md)

## Qwen3.8 Flash-Next performance on v73, by context depth

These historical results use the **Vulkan GGUF server** with a pruned
MTP head. The 1M test submitted 256 new tokens after restoring a saved slot.
The [cached RAD1 requests above](#rad1-performance-on-gfx1151) reused prefixes in memory.

| depth | prefill or step, t/s | decode with MTP, t/s (ms/token) | draft acceptance | TTFT after slot restore |
|---|---:|---:|---:|---:|
| 8k | 818.7 (cold prompt) | — | — | — |
| 32k | 642.0 (cold prompt) | 41.7 (23.96) | 0.817 | — |
| 128k | 585.5 (cold prompt) | — | — | — |
| 262k | 718.5 (step) | 52.2 (19.16) | 0.800 | — |
| 524k | 677.1 (step) | — | — | — |
| 1M | 615.4 (step) | 57.2 (17.47) | 0.877 | 1 247 ms |

GTT after load: 104 538 MiB (admission bar 109 216 MiB). Cold fill 0 → 1 046 528 tokens: 26.60 min (sum of 17 step walls).
Hands (Radeon 780M, `:v77k`): 28.8 t/s on a short chat, first request after start. "—" = not measured on v73.
Per-run tables and the method: [docs/s1/BENCHMARKS.md](docs/s1/BENCHMARKS.md).

Measurement setup:

- Host s1: Ryzen AI Max+ 395, Radeon 8060S (gfx1151), 128 GB LPDDR5x, GTT 108 GiB (`ttm.pages_limit=28311552`), GPU DPM level
  `high` while busy, kernel 7.0.0-38-generic, Mesa 26.0.8 RADV and Vulkan loader 1.4.341 inside the image.
- Image `flash-next:vulkan-v73` (rev `7597206a9`), llama-server, the 1M compose of `deploy/s1/` without `--cache-disk*`.
- Weights: Qwen3.8-Flash-Next-Uncensored i1-Q4_K_M (mradermacher, 110.97 GiB) + mmproj f16. Draft: the MTP head pruned to a
  65 536-token vocabulary (not published); the public setup uses the full-vocabulary head, so the decode column is an upper
  bound for it.
- `-c 1048576 --parallel 1`, KV q8_0, `-b 2048 -ub 2048`, flash attention on, YaRN x4 over 262 144, QSA ratio 4 from 65 536
  tokens (dense below), MTP `n-max 5`, `p-min 0.7`, probabilistic draft sampling; temp 0.7, top-p 0.8, top-k 20, reasoning off.
- Cold prompt = one prompt with `cache_prompt` false (8k: one deploy smoke prompt; 32k: 2 reps; 128k: the first request).
- Step = the 65 536-token append that reaches the depth; t/s of that step. Fill = sum of the step walls.
- Decode = ms per token, worst of 3 windows of 128 tokens, continuous history, draft on, fixed text corpus. Decode speed depends
  on draft acceptance, which depends on the text.
- TTFT = 256 new tokens after restoring a saved 1M conversation, mean of 2 restored reps.
- Single runs; noise band about ±1.5 %.
- No stock llama.cpp or other-engine numbers were measured on v73; the only cross-engine number is the dated v60 stock comparison.

## Against upstream and other Strix Halo engines

These historical comparisons cover the Vulkan GGUF path. The stock row
uses the measured v60 baseline. The other rows use published results
with the dates, quantizations and contexts shown.

| engine | backend | max context on a 128 GB box | prefill vs ours | decode vs ours | source / date |
|---|---|---|---|---|---|
| stock llama.cpp b10689, same GGUF | Vulkan | 262 144 (dense); no working MTP for this model | ours (v60) +46 % on a cold 32k prompt | ours (v60) +49 % at 261k, MTP off on both | measured by us, 2026-10-16 (last stock baseline) |
| Strata (Niko1221/Strata, open) | HIP / CUDA, Strix Halo port, int8 KV | ≤ 131k | ×1.8–2 ours at 8k–128k (≈ 1 160–1 320 t/s flat, 4-bit) | parity (IQ4_XS 53–54 t/s at 8k, 51 at 128k) | their Linux Strix Halo numbers, 2026-10 |
| halogen-flash-server (closed) | HIP | below 1M (exact limit not checked) | ≈ ×3 ours | parity | their numbers, as of 2026-10-11 |
| Nathan/halo-box | Vulkan fork | not checked | ≈ ×1.7–1.9 ours at ≤ 32k | not checked | read 2026-10-28, before its GEMM loaders were ported here in v68 (+12 % here); not re-compared |

## What this fork is for

The Vulkan GGUF path targets long Flash-Next sessions on stock Mesa RADV.

- 1M-token context in one slot on a 128 GB Strix Halo.
- QSA sparse attention with a bit-exact top-k: the model's own indexer, verified against the dense path by an oracle gate.
- In the v73 test, decode reached 57.2 tok/s at 1M and 41.7 tok/s at 32k.
- A disk prompt cache for resuming a saved 1M conversation.
- MTP speculative decoding on Vulkan.

## What is in it

- QSA sparse attention: the indexer picks 2 051 cells per query in the 12 full-attention layers; fused top-k select (v3 on
  gfx1151), indexed flash attention, persistent pooled-key cache, incremental census; dense below 65 536 tokens.
- GDN commit-by-replay: after a speculative verify the Gated-DeltaNet state is committed by replaying the accepted tokens
  instead of keeping one state plane per draft position; default on gfx1151, off elsewhere.
- MTP speculative decoding: the MTP head drafts on Vulkan, sparse at depth; probabilistic draft sampling; trimmed host phase
  per round (`LLAMA_SPEC_OVERLAP=1`).
- Graph and allocation-plan cache between decode steps.
- Flat memory: compute buffers reserved at load, KQ mask from cell metadata, GTT admission that delays a prefill chunk instead
  of overrunning GTT.
- Disk prompt cache with recurrent checkpoints, asynchronous and incremental saves, restore instead of re-prefill.
- Vulkan kernels for RDNA3/RDNA3.5 coopmat1: MoE `mul_mat_id` tiles and loaders, dense GEMM tile table, flash-attention
  layouts, QSA score epilogue, hyper-connection fusions (the hc-mix tail in one shader, combine + RMS norm in one dispatch),
  GDN fusions, decode fusions of the shared-expert tail and the GDN q/k gate at ≤ 32 rows, and a pipeline prewarm for the
  decode and prefill shapes.
- Hands profile for the Radeon 780M (gfx1103): five slots, IQ3_S experts with Q8_0 hyper-connection and head weights.
- webui for long agent sessions: auto-compaction, continuation from the stop point, per-chat reasoning levels, timing per reply.

See the [numbered changes](docs/s1/PATCHES.md) and [runtime settings](docs/s1/KNOBS.md).
The Flash-Next (`qwen4exp`) Vulkan measurements cover gfx1151 and gfx1103.
The graph cache, disk cache, GTT admission and WebUI are backend-generic.
The separate [RAD1 engine and GGML tests](#rad1-text-and-ggml-on-gfx1151) use HIP on gfx1151.

## Running it

```sh
git clone -b s1-public https://github.com/vahpetr/llama.cpp-s1-fork && cd llama.cpp-s1-fork
deploy/s1/setup-brain.sh --dry-run && deploy/s1/setup-brain.sh           # Strix Halo: default Radiance 1M brain
bash deploy/balkon/setup-hands.sh --dry-run && bash deploy/balkon/setup-hands.sh   # Radeon 780M: 5-slot hands
```

Choose one brain profile per GPU. Qwen4 can also be started directly with its
[compose file](deploy/s1/docker-compose.brain-qwen4-1m.yml) after downloading the
[weights](docs/s1/WEIGHTS.md#qwen4-35b-a3b). Host settings are in [HOST-TUNING.md](docs/s1/HOST-TUNING.md).

## For AI agents

1. Entry points: `deploy/s1/setup-brain.sh` (brain), `deploy/balkon/setup-hands.sh` (hands), `deploy/setup-common.sh` (shared
   checks), `deploy/README.md` (what the scripts do, by-hand route).
2. [Radiance](deploy/radiance/README.md), [Hy4.1](deploy/hy41/README.md) and GGUF Compose files: `deploy/s1/docker-compose.brain-1m.yml` (1M), `deploy/s1/docker-compose.brain-524k.yml` (524k),
   `deploy/s1/docker-compose.brain-qwen4-1m.yml` (native Qwen4), `deploy/s1/docker-compose.brain-muse-1m.yml` (Muse),
   `deploy/balkon/docker-compose.hands.yml` (hands).
3. Run every script with `--dry-run` first: it prints each check, file and size and changes nothing.
4. For GGUF the scripts check docker and the compose plugin, the Hugging Face CLI, free disk, the GTT limit and the Vulkan device; they
   download the weights, check sha256, (hands) re-encode with `tools/s1/gguf_hc_q8.py`, pull the image, start the compose and
   smoke-test it.
5. Hardware for the 1M brain: Strix Halo with 128 GB and GTT 108 GiB (`ttm.pages_limit=28311552`). For the hands: a Radeon
   780M-class box with 96 GB and GTT 78 GiB.
6. GGUF weights and sha256: [docs/s1/WEIGHTS.md](docs/s1/WEIGHTS.md). About 160 GB free disk for Flash-Next brain downloads and 150 GB for the hands. Qwen4 sizes and the separate Muse files are listed with the weights.
7. For GGUF builds choose the v86 image with `LLAMA_S1_IMAGE`. For an s1 source build, use the [tracked-source build recipe](deploy/README.md#the-image).
8. Verify: `curl -sf http://127.0.0.1:8000/health`, `/props` shows `n_ctx` 1048576, then one chat request
   ([docs/s1/DEPLOY.md](docs/s1/DEPLOY.md), "Smoke checks").
9. Flags and environment knobs with defaults and classes: [docs/s1/KNOBS.md](docs/s1/KNOBS.md).
10. Code map, tags, test contract, exactness classes: [AGENTS.md](AGENTS.md).

## Known limitations

- No context shift: the recurrent layers forbid it; the client must compact before the window is full (the bundled webui does).
- Accuracy at 1M is not gated. Check answers that depend on deep recall.
- Two slots give no extra total throughput on these boxes; a second slot is for concurrency only.
- After a checkpoint rewind the continuation can differ from a fresh prefill at near-tie tokens (same math, different batch
  shape). The restored state is verified; the text is not guaranteed byte-identical.
- Disk-cache entries are tied to a cache key. Keep v86 storage separate from earlier releases. [docs/s1/DEPLOY.md](docs/s1/DEPLOY.md) has the details.
- One model load per GPU at a time: a build or a second load next to a loaded 1M model has run the 128 GB box out of memory.
- Single-user setups; no multi-tenant hardening beyond upstream's.
- The 524k profile has no v73 measurements; the 780M chat number comes from v77k. See the [v81 validation scope](docs/s1/RELEASE-NOTES.md#v81) for earlier single-slot results.

## Upstream and license

Based on [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) via drluoto's `strix-halo-flash-next` branch (b10664) and
upstream PR #27742 (Qwen3.8-Flash-Next), plus selected upstream back-ports. Upstream's documentation is in `docs/`. One change is
open upstream as PR #28118.

llama.cpp uses the [MIT License](LICENSE). Copyright (c) 2023-2026
The ggml authors. The fork follows that license except where file headers
or component licenses specify other terms. For example, the
[RAD1 model builder](tools/rad1-direct/build-models.sh) uses Apache-2.0.
Third-party components retain their licenses.
See [Radiance provenance](vendor/radiance/IMPORT.md),
[Apache-2.0](vendor/radiance/LICENSE), [NOTICE](vendor/radiance/NOTICE)
and the [LFM terms](vendor/radiance/core/server/adapters/LICENSE.lfm)
for the included Liquid AI prompt text. Check the separate model terms.
