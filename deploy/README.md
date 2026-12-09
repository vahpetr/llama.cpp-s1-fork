# Running the Qwen3.8 Flash-Next brain and 780M hands

On s1, `deploy/s1/setup-brain.sh` starts **Qwen3.8 Flash-Next at 1M** by default. Use
`BRAIN_CTX=524k` for its smaller context. To select the optional native Qwen4 profile in setup, use
`BRAIN_MODEL=qwen4`. All three profiles run with image `vahpetr/llama-cpp-s1-fork:v78-qwen4`
(engine `ffb9df672`). Flash-Next uses this checkout's templates and a separate MTP head.
Native Qwen4 reads the template and sparse-attention metadata from its target GGUF.
The Radeon 780M hands use the stable `:v77k` image.

| file | box | context | image | GTT after load | needs GTT |
|---|---|---|---|---|---|
| `s1/docker-compose.brain-1m.yml` | Ryzen AI Max+ 395, 128 GB | 1 048 576, 1 slot | `:v78-qwen4` | 104 538 MiB (v73 deploy smoke) | 108 GiB |
| `s1/docker-compose.brain-524k.yml` | Ryzen AI Max+ 395, 128 GB | 525 312, 1 slot | `:v78-qwen4` | not measured on v73 | less than the 1M profile |
| `s1/docker-compose.brain-qwen4-1m.yml` | Ryzen AI Max+ 395, 128 GB | 1 048 576 native, 1 slot | `:v78-qwen4` | — | tested with 108 GiB |
| `balkon/docker-compose.hands.yml` | Ryzen 9 7940HS + 780M, 96 GB | 917 504 pool, 5 slots | `:v77k` | not measured on v73 | 78 GiB |

First set the host up ([docs/s1/HOST-TUNING.md](../docs/s1/HOST-TUNING.md)): without the GTT change none of these load.
Step by step, the upgrade (v60–v76 share v77's disk-cache key; v59 needs an adopt step) and the rollback to `:v75`:
[docs/s1/DEPLOY.md](../docs/s1/DEPLOY.md). Why these weights: [docs/s1/WEIGHTS.md](../docs/s1/WEIGHTS.md). Every flag and knob:
[docs/s1/KNOBS.md](../docs/s1/KNOBS.md).

## The scripts

```sh
git clone -b s1-public https://github.com/vahpetr/llama.cpp-s1-fork && cd llama.cpp-s1-fork

deploy/s1/setup-brain.sh                # on s1: default Qwen3.8 Flash-Next, 1M
```

For the 524k Flash-Next profile, run `BRAIN_CTX=524k deploy/s1/setup-brain.sh`.
To select native Qwen4 instead, run `BRAIN_MODEL=qwen4 deploy/s1/setup-brain.sh`.
On the 780M hands box, run `bash deploy/balkon/setup-hands.sh`.

Both are idempotent and resumable (re-run after an interrupted download; finished steps are skipped) and take
`--dry-run` (print every step and size, change nothing) and `--only download|encode|up`. What they do:

1. **Check** docker + the compose plugin, the Hugging Face CLI (`hf` or `huggingface-cli`; install with
   `pipx install 'huggingface_hub[cli]'` or `uv tool install 'huggingface_hub[cli]'`), free disk, the GTT limit (warns below what
   the profile needs and sets the admission bar to GTT - 3 424 MiB), the Vulkan device on the host and inside the image.
2. **Download and verify** each file with `hf download <repo> <file> --local-dir models/`, then sha256 against the values
   embedded in the script (as of 2026-10-10; equal to the HF LFS ids). A verified file is not re-hashed unless it changes.
   - Qwen4 downloads the pinned GGUF shards and the auxiliary files needed by its selected settings. See [weights and checksums](../docs/s1/WEIGHTS.md#qwen4-35b-a3b).
   - The Flash-Next MTP draft head is dzannotti's full-vocabulary export. My production draft head is a vocabulary-pruned variant built
     from my own traffic (not published), so the README decode numbers are an upper bound for the public setup.
   - Flash-Next brain: mradermacher's i1-Q4_K_M comes as three 40 GB parts. The script downloads one part, appends it, deletes it, then the
     next, so the peak is the 119 GB file + one part (~160 GB free needed in total). Plus the vision projector (0.9 GB) and the
     MTP draft head (2.6 GB).
   - Hands: SC117's IQ3_S shards (55 + 29 GB), a Q8_0 export of the official MTP head (4.1 GB, only as the source of the Q8_0
     LM head and embedding), the projector and the draft head. ~150 GB free needed; `PRUNE=1` deletes the 59 GB of sources after
     a verified re-encode.
3. **Re-encode (hands only, CPU, a few minutes):** `tools/s1/gguf_hc_q8.py` turns the 290 BF16 `hc_*` tensors into Q8_0 and
   copies `output.weight` + `token_embd.weight` from the Q8_0 head, in one pass. The script checks that exactly those 292
   tensors changed type, compares the result with my file's sha256, and hardlinks the untouched PLE shard (no 29 GB copy).
4. **Image:** `docker pull vahpetr/llama-cpp-s1-fork:v78-qwen4` (s1) or `:v77k` (balkon). For a local build, use the archive recipe below.
5. **Start** the compose file, wait for `/health` (up to 15-20 min; the brain's first start pre-reads the 33 GiB PLE range),
   print the expected GTT and fill time, and smoke-test: `/props` n_ctx, one short completion, `/disk-cache` own key and entries.

Defaults: models in `deploy/<box>/models`, slots and the disk prompt cache in `deploy/<box>/slots`; override with `MODELS_DIR`,
`SLOTS_DIR`, `LLAMA_S1_IMAGE`. The scripts refuse to start a second llama-s1 container on the same GPU.

## The image

Pull the profile image for the distributed binaries and runtime. A local Vulkan build uses the `server` target
from `.devops/vulkan.Dockerfile`. Its runtime package list includes Mesa, Vulkan, ffmpeg and curl. From the
repository root, with the GPU free, pass only tracked source to Docker. After provisioning weights, select
your local tag when starting the desired profile:

```sh
git archive HEAD | docker build -f .devops/vulkan.Dockerfile --target server \
  --build-arg APP_REVISION="$(git rev-parse HEAD)" -t llama-s1:local -
LLAMA_S1_IMAGE=llama-s1:local docker compose -f deploy/s1/docker-compose.brain-1m.yml up -d --no-build --pull never
```

The stable `:v77`, `:v77k` and `:latest` tags share digest
`sha256:2246036010b99dfe036f2ebd2d5e6b6a60cea3d077f10f3d053f207cdf9eee7b` (engine `ba604efa9`).
The previous `:v75` and `:v75k` digest is
`sha256:2294d64d4fc0faa11a57534844aa092fea0f5a7f75506d0bf8d06d95b375a0d6` (engine `4a55d9173`).
Use each historical image with its matching [compose revision](../docs/s1/DEPLOY.md#5-rollback).

## By hand

The compose files work without the scripts: put the files the script would download into `models/` (names in the scripts and
in [WEIGHTS.md](../docs/s1/WEIGHTS.md)), then `docker compose -f <file> up -d`. For Qwen4, place the files under
`deploy/s1/models/qwen4-35b-a3b/` and run `docker compose -f deploy/s1/docker-compose.brain-qwen4-1m.yml up -d`.
The endpoint defaults to `http://127.0.0.1:8000`. Set `QWEN4_PORT` for a different port. The compose creates a
separate slot directory for each Qwen4 context, vision and MTP configuration. Use `QWEN4_CTX` for a shorter
context, `QWEN4_VISION=0` for text only, or `QWEN4_MTP=1` to enable the Q4_0 draft head.

## First start with Flash-Next

- **GTT after load** (`cat /sys/bus/pci/devices/<bdf>/mem_info_gtt_used`): brain-1m 104 538 MiB on v73, up to 105 364 MiB over a
  full 1M fill (admission bar 109 216 MiB on my host). `--kv-graph-span 0` reserves the compute buffers for the full span at
  load, so an allocation error at load means the GTT limit is too small. The 524k and hands profiles have no v73 GTT measurement.
- **Log proofs** (`-lv 4`): `n_ctx = 1048576` (or 525312), `freq_scale = 0.25` for target and draft, the QSA ratio line,
  `graph cache: K = 8`, `kq_vis: on`, and on gfx1151 `qsa_topk: onepass on`, `qsa_topk: v3 on (... from 2 rows ...)`,
  `qsa_bias_fold: on`, `gdn_replay: on (default on gfx1151)`, `hc_tail_fuse: on`, `add_rms_rows: on`,
  `qwen4exp merge plan: on (default on gfx1151)`, `prewarm_shapes: on`, `decode_fuse: on`. An `off (<reason>)` line names what is missing on your device.
- **Speed** on s1 (v73): [docs/s1/BENCHMARKS.md](../docs/s1/BENCHMARKS.md).
- **Host RAM:** the PLE table lives in the page cache, so `MemAvailable` sits at a few GiB on s1 with the brain loaded. That is
  normal. Do not start a second model or a big build on the same box.
- **Disk prompt cache** (`slots/prompt-cache/<profile>`): ~15 KB per cached token (the v73 1M slot file is 17.09 GiB). One
  directory per profile. Each build key has its own `ns-<key>` subdirectory; a new key starts empty unless you adopt the old one
  (`--cache-disk-adopt`, docs/s1/DEPLOY.md). Namespaces of other keys are left alone until they sit idle past the TTL or
  together pass half the quota; an adopted one is never removed.
- **Endpoints:** `/health`, `/metrics` (Prometheus; `disk_cache_*`), `/slots`, `GET /disk-cache`, the webui at `/`.
