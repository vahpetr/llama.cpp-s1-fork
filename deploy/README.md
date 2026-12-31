# Running the Qwen3.8 Flash-Next brain and 780M hands

On s1, `deploy/s1/setup-brain.sh` defaults to **Qwen3.8 Flash-Next
Uncensored Radiance 1M**. Use `BRAIN_CTX=256k` for native context.
See the [Radiance profiles](radiance/README.md) for GPU, disk, model and
gateway requirements. [Hy4.1 GGUF](hy41/README.md) has its own server.

The [optional RAD1 text server](rad1/README.md) in v85 requires an explicit
model and profile. It uses its own loopback API and has no media gateway.
Use the same guide to check Mistral GGML graphs on CPU or HIP.

## Vulkan GGUF profiles

Choose `BRAIN_MODEL=qwen38` for the 1M GGUF or `BRAIN_CTX=524k` for its
smaller variant. `BRAIN_MODEL=qwen4` selects Qwen4.
These use the v82 main engine in `v85`. Flash-Next uses this checkout's templates and a separate MTP head.
Native Qwen4 reads the template and sparse-attention metadata from its target GGUF.
The optional Muse GGUF profile uses v85 with three user-supplied GGUFs. The Radeon 780M hands use `:v85k`.

**Network change.** The host port now defaults to `127.0.0.1:8000` for Flash-Next and the hands.
Set `LLAMA_S1_BIND` to a specific host IP to reach it on a protected network. The old `0.0.0.0`
setting publishes every interface. Use `QWEN4_BIND` or `MUSE_BIND` for those models.
The examples have no authentication. Treat `/slots` and `/disk-cache` as privileged interfaces.

| file | box | context | image | GTT after load | needs GTT |
|---|---|---|---|---|---|
| `s1/docker-compose.brain-1m.yml` | Ryzen AI Max+ 395, 128 GB | 1 048 576, 1 slot | `:v85` | 104 538 MiB (v73 deploy smoke) | 108 GiB |
| `s1/docker-compose.brain-524k.yml` | Ryzen AI Max+ 395, 128 GB | 525 312, 1 slot | `:v85` | not measured on v73 | less than the 1M profile |
| `s1/docker-compose.brain-qwen4-1m.yml` | Ryzen AI Max+ 395, 128 GB | 1 048 576 native, 1 slot | `:v85` | — | tested with 108 GiB |
| `s1/docker-compose.brain-muse-1m.yml` | Ryzen AI Max+ 395, 128 GB | 1 048 576, 1 slot | `:v85` | — | tested with 108 GiB |
| `balkon/docker-compose.hands.yml` | Ryzen 9 7940HS + 780M, 96 GB | 917 504 pool, 5 slots | `:v85k` | not measured on v73 | 78 GiB |

Check the host's GTT capacity before use ([HOST-TUNING.md](../docs/s1/HOST-TUNING.md)).
For upgrades and rollback see
[docs/s1/DEPLOY.md](../docs/s1/DEPLOY.md). Why these weights: [docs/s1/WEIGHTS.md](../docs/s1/WEIGHTS.md). Every flag and knob:
[docs/s1/KNOBS.md](../docs/s1/KNOBS.md).

## The GGUF setup scripts

```sh
git clone -b s1-public https://github.com/vahpetr/llama.cpp-s1-fork && cd llama.cpp-s1-fork

BRAIN_MODEL=qwen38 deploy/s1/setup-brain.sh     # GGUF 1M
```

For the 524k Flash-Next profile, run `BRAIN_CTX=524k deploy/s1/setup-brain.sh`.
To select native Qwen4 instead, run `BRAIN_MODEL=qwen4 deploy/s1/setup-brain.sh`.
On the 780M hands box, run `bash deploy/balkon/setup-hands.sh`.

Both are idempotent and resumable (re-run after an interrupted download; finished steps are skipped) and take
`--dry-run` (print every step and size, change nothing) and `--only download|encode|up`. What they do:

1. **Check** Docker and a Compose plugin with lifecycle hooks ([2.30.0 or newer](https://github.com/docker/compose/releases/tag/v2.30.0) for `post_start`), the Hugging Face CLI (`hf` or `huggingface-cli`; install with
   `pipx install 'huggingface_hub[cli]'` or `uv tool install 'huggingface_hub[cli]'`), free disk, the GTT limit (warns below what
   the profile needs and sets the [admission bar](#sparse-kv-on-the-1m-flash-next-profile)), the Vulkan device on the host and inside the image.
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
4. **Image.** To use a local image, [build locally](#the-image) and export `LLAMA_S1_IMAGE=llama-s1:v85-local`.
5. **Start** the compose file, wait for `/health` (up to 15-20 min; the brain's first start pre-reads the 33 GiB PLE range),
   print the expected GTT and fill time, and smoke-test: `/props` n_ctx, one short completion, `/disk-cache` own key and entries.

## Storage

`MODELS_DIR` and `SLOTS_DIR` default to `deploy/s1/{models,slots}` for the brain and
`deploy/balkon/{models,slots}` for the hands. Use absolute paths for overrides.
The scripts create the selected slot directory with a private umask. Direct Compose users must create
it before starting. Each container sees only its own subdirectory as `/slots`.

| Profile | Host path relative to `SLOTS_DIR` |
|---|---|
| Qwen3.8 Flash-Next 1M | `v85/brain-1m` |
| Qwen3.8 Flash-Next 524k | `v85/brain-524k` |
| Native Qwen4 | `v85/qwen4-<ctx>-v<vision>-mtp<mtp>` (default `v85/qwen4-1048576-v1-mtp0`) |
| Muse | `v85/muse-1m` |
| Hands | `v85/hands` |

Use an operator-owned directory with mode 0700 and a trusted parent. Existing directories keep their
permissions. Allow space for manual snapshots in addition to the disk cache. The cache quota is
200 GiB per enabled namespace, with no shared limit across profiles. Monitor free space.
Keep older slots and caches in their original directories. Run only one model per GPU at a time.

### Sparse KV on the 1M Flash-Next profile

The setup script detects the counter for a single GPU. With multiple AMD GPUs it asks you to set the path explicitly.
Direct Compose users need the same export for every invocation, including `config` and `down`.
In a shell with exactly one AMD GPU, run

```sh
export LLAMA_GTT_USED_PATH="$(realpath -e /sys/bus/pci/drivers/amdgpu/*/mem_info_gtt_used)"
test -r "$LLAMA_GTT_USED_PATH" && cat "$LLAMA_GTT_USED_PATH"
```

On multiple GPUs select the correct `/sys/bus/pci/devices/<bdf>/mem_info_gtt_used` explicitly.
The counter must also be readable inside the container. Before increasing residency, the Vulkan
allocator checks the configured GTT limit, at least 8 GiB of free swap and memory pressure
(`full avg10` below 15 in `/proc/pressure/memory`). Brain setup caps sparse GTT usage at
the smaller of 109216 MiB and the host GPU total minus 1024 MiB. For dense profiles it
uses the measured total minus 3424 MiB. Direct Compose users should set
`LLAMA_GTT_ADMISSION_MIB` for their actual GPU. The example defaults to 109216 MiB.

The 1M Flash-Next profile sets `LLAMA_SPARSE_KV_RESERVE_MIB=8192`.
After projected growth, `MemAvailable` must cover both the reserve and one more step
(take the larger of the two). The sum of `MemFree`, `Active(file)`, `Inactive(file)` and
`SReclaimable` must still cover 6 GiB. GTT measures addressable GPU memory and shares the
physical host pool on this APU. The GTT and host limits cannot be added together.
Check the counter, `/proc/meminfo` and pressure inside the container before accepting traffic.
An unreadable counter or low headroom can stop a request. See the [503 handling notes](../docs/s1/RELEASE-NOTES.md#v82).
The dense 524k profile is an alternative for requests that fit the smaller context.

## The image

For a local Linux amd64 build with all servers, use the [v85 recipe](image/README.md).
It adds the RAD1 suite to the [pinned v84-long-r1 image](../docs/s1/RELEASE-NOTES.md#v84-long-r1)
and retains the separate DeepSeek V4.1 server. The Compose defaults `:v85` and `:v85k`
refer to the same amd64 payload.

For a standalone Qwen and Muse build, use [the Vulkan Dockerfile](../.devops/vulkan.Dockerfile)
with BuildKit and the `s1-server` target. This builds the checked-out WebUI with Node 24
and embeds it locally, with no UI fallback download. It enables Vulkan, dynamic CPU backends,
subprocess support and video, and includes `llama-tokenize`, ffmpeg, curl, Git, SSH client
and ripgrep. Compiling Vulkan uses one job. Set `--build-arg S1_BUILD_JOBS=1` to reduce
parallelism for the remaining build (default 2). The generic `server` target is still the
Dockerfile default. Use a clean checkout and keep weights and slots outside the build context.
From the repository root, stop other large jobs on the same host before compiling.

```sh
git archive HEAD | docker build -f .devops/vulkan.Dockerfile --target s1-server \
  --build-arg APP_REVISION="$(git rev-parse HEAD)" -t llama-s1:local -
docker run --rm --network none --read-only llama-s1:local --version
# Install weights first and use a separate slot root for a local build.
export SLOTS_DIR="$HOME/.local/share/llama-s1/slots-local"
# Export LLAMA_GTT_USED_PATH as above for this profile.
(umask 077 && mkdir -p "$SLOTS_DIR/v85/brain-1m")
LLAMA_S1_IMAGE=llama-s1:local docker compose -f deploy/s1/docker-compose.brain-1m.yml up -d --no-build --pull never
```

Use `LLAMA_S1_IMAGE` to select a tag or digest. The GGUF setup scripts also accept `BUILD=1`,
which defaults to `llama-s1:local` and sends the working tree to Docker.
This builds only the main engine. To use the complete v85 image, leave `BUILD` unset
and set `LLAMA_S1_IMAGE=llama-s1:v85-local`.
Prefer the `git archive` recipe above to exclude untracked files. Network access is needed
for public base images, npm and Ubuntu packages. Toolchain, dependencies, revision metadata,
UI bytes and layer history can differ. This procedure does not reproduce the Hub digest.

The historical `:v77` and `:v77k` tags share digest
`sha256:2246036010b99dfe036f2ebd2d5e6b6a60cea3d077f10f3d053f207cdf9eee7b` (engine `ba604efa9`).
The previous `:v75` and `:v75k` digest is
`sha256:2294d64d4fc0faa11a57534844aa092fea0f5a7f75506d0bf8d06d95b375a0d6` (engine `4a55d9173`).
Use each historical image with its matching [compose revision](../docs/s1/DEPLOY.md#5-rollback).

## By hand

Install the [weights](../docs/s1/WEIGHTS.md) and create the [slot directory](#storage) first.
Set `VIDEO_GID` and `RENDER_GID` if `getent group video render` shows different group IDs on your host.
For Qwen4, place the files under `deploy/s1/models/qwen4-35b-a3b/` and run from the repository root

```sh
(umask 077 && mkdir -p deploy/s1/slots/v85/qwen4-1048576-v1-mtp0)
docker compose -f deploy/s1/docker-compose.brain-qwen4-1m.yml up -d
```

The endpoint defaults to `http://127.0.0.1:8000`. Set `QWEN4_PORT` for a different port. Use a
separate slot directory for each Qwen4 context, vision and MTP configuration. Use `QWEN4_CTX` for a shorter
context, `QWEN4_VISION=0` for text only, or `QWEN4_MTP=1` to enable the Q4_0 draft head.
The primary configuration is 1048576 tokens, vision on and MTP off. Treat overrides as
separate configurations. With `--no-chat-input-special` the template supplies control tokens.
`LLAMA_CHAT_INPUT_BPE=1` joins eligible text across ordinary boundaries, including for
text-only input without a projector. Ambiguous blocks keep their original protected cuts.
With vision disabled a request containing an attachment requires a different configuration.
The raw completion endpoint and ordinary language instructions are outside this protection.

## Muse Glimmer 1.5 30B

Supply the [three matching GGUFs](../docs/s1/WEIGHTS.md#muse-glimmer-15-30b).
This profile uses dense global KV, bounded F16 local attention, host DFlash2 (7 draft tokens)
and `LLAMA_MUSE_SLOT_EXACT=1`. It supports manual save and conditional restore.
There is no automatic disk prompt cache and no setup-script download for Muse.

```sh
(umask 077 && mkdir -p deploy/s1/slots/v85/muse-1m)
docker compose -f deploy/s1/docker-compose.brain-muse-1m.yml up -d --wait
docker logs llama-s1-brain-muse 2>&1 | grep -F 'muse_slot_exact: enabled=1'
curl -fsS http://127.0.0.1:8000/health
```

Wait for the model to finish loading before checking health or saving a slot. If you change the
model, draft or KV configuration, give it a separate `SLOTS_DIR`.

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
- **Disk prompt cache** (`/slots/prompt-cache/<profile>`): ~15 KB per cached token (the v73 1M slot file is 17.09 GiB). One
  directory per profile. Each build key has its own `ns-<key>` subdirectory. Start v85 with an empty directory.
  Unrelated namespaces in a shared directory can be removed by cache cleanup.
- **Endpoints:** `/health`, `/metrics` (Prometheus; `disk_cache_*`), `/slots`, `GET /disk-cache`, the webui at `/`.
