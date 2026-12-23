# Running the Qwen3.8 Flash-Next brain and 780M hands

On s1, `deploy/s1/setup-brain.sh` starts **Qwen3.8 Flash-Next at 1M** by default. Use
`BRAIN_CTX=524k` for its smaller context. To select the optional native Qwen4 profile in setup, use
`BRAIN_MODEL=qwen4`. All three profiles run with image `vahpetr/llama-cpp-s1-fork:v79`
(engine `a9384e453`). Flash-Next uses this checkout's templates and a separate MTP head.
Native Qwen4 reads the template and sparse-attention metadata from its target GGUF.
The optional Muse profile uses v79 with three user-supplied GGUFs. The Radeon 780M hands use `:v79k`.

**Network change.** The host port now defaults to `127.0.0.1:8000` for Flash-Next and the hands.
Set `LLAMA_S1_BIND` to a specific host IP to reach it on a protected network. The old `0.0.0.0`
setting publishes every interface. Use `QWEN4_BIND` or `MUSE_BIND` for those models.
The examples have no authentication. Treat `/slots` and `/disk-cache` as privileged interfaces.

| file | box | context | image | GTT after load | needs GTT |
|---|---|---|---|---|---|
| `s1/docker-compose.brain-1m.yml` | Ryzen AI Max+ 395, 128 GB | 1 048 576, 1 slot | `:v79` | 104 538 MiB (v73 deploy smoke) | 108 GiB |
| `s1/docker-compose.brain-524k.yml` | Ryzen AI Max+ 395, 128 GB | 525 312, 1 slot | `:v79` | not measured on v73 | less than the 1M profile |
| `s1/docker-compose.brain-qwen4-1m.yml` | Ryzen AI Max+ 395, 128 GB | 1 048 576 native, 1 slot | `:v79` | — | tested with 108 GiB |
| `s1/docker-compose.brain-muse-1m.yml` | Ryzen AI Max+ 395, 128 GB | 1 048 576, 1 slot | `:v79` | — | tested with 108 GiB |
| `balkon/docker-compose.hands.yml` | Ryzen 9 7940HS + 780M, 96 GB | 917 504 pool, 5 slots | `:v79k` | not measured on v73 | 78 GiB |

Check the host's GTT capacity before use ([HOST-TUNING.md](../docs/s1/HOST-TUNING.md)).
For upgrades and rollback see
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

1. **Check** Docker and a Compose plugin with lifecycle hooks ([2.30.0 or newer](https://github.com/docker/compose/releases/tag/v2.30.0) for `post_start`), the Hugging Face CLI (`hf` or `huggingface-cli`; install with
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
4. **Image:** `docker pull vahpetr/llama-cpp-s1-fork:v79` (s1) or `:v79k` (balkon). For a local build, use the archive recipe below.
5. **Start** the compose file, wait for `/health` (up to 15-20 min; the brain's first start pre-reads the 33 GiB PLE range),
   print the expected GTT and fill time, and smoke-test: `/props` n_ctx, one short completion, `/disk-cache` own key and entries.

## Storage

`MODELS_DIR` and `SLOTS_DIR` default to `deploy/s1/{models,slots}` for the brain and
`deploy/balkon/{models,slots}` for the hands. Use absolute paths for overrides.
The scripts create the selected slot directory with a private umask. Direct Compose users must create
it before starting. Each container sees only its own subdirectory as `/slots`.

| Profile | Host path relative to `SLOTS_DIR` |
|---|---|
| Qwen3.8 Flash-Next 1M | `v79/brain-1m` |
| Qwen3.8 Flash-Next 524k | `v79/brain-524k` |
| Native Qwen4 | `v79/qwen4-<ctx>-v<vision>-mtp<mtp>` (default `v79/qwen4-1048576-v1-mtp0`) |
| Muse | `v79/muse-1m` |
| Hands | `v79/hands` |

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
allocator checks the configured GTT limit, at least 8 GiB of free swap and a memory PSI
`full avg10` below 15. After growth it requires `MemAvailable` for one more allocation step
and at least 6 GiB across `MemFree`, `Active(file)`, `Inactive(file)` and `SReclaimable`.
Missing readings or insufficient headroom can prevent a request from proceeding.
Use the dense 524k profile where these conditions cannot be met.

## The image

Pull the profile image for the distributed binaries and runtime. A local Vulkan build uses the `server` target
from `.devops/vulkan.Dockerfile`. Its runtime package list includes Mesa, Vulkan, ffmpeg and curl. From the
repository root, with the GPU free, pass only tracked source to Docker. After provisioning weights, select
your local tag when starting the desired profile:

```sh
git archive HEAD | docker build -f .devops/vulkan.Dockerfile --target server \
  --build-arg APP_REVISION="$(git rev-parse HEAD)" -t llama-s1:local -
# Export LLAMA_GTT_USED_PATH as above for this profile.
(umask 077 && mkdir -p deploy/s1/slots/v79/brain-1m)
LLAMA_S1_IMAGE=llama-s1:local docker compose -f deploy/s1/docker-compose.brain-1m.yml up -d --no-build --pull never
```

Use `LLAMA_S1_IMAGE` to select a build or pin the [v79 digest](../docs/s1/RELEASE-NOTES.md#v79).
`BUILD=1` defaults to `llama-s1:local` and sends the checkout as its build context.
Use a clean checkout and keep custom data directories outside it. Prefer the `git archive`
recipe above to exclude untracked files. A standalone build uses a different runtime and can
report a different revision or embed different UI assets. It cannot reproduce the Hub digest.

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
(umask 077 && mkdir -p deploy/s1/slots/v79/qwen4-1048576-v1-mtp0)
docker compose -f deploy/s1/docker-compose.brain-qwen4-1m.yml up -d
```

The endpoint defaults to `http://127.0.0.1:8000`. Set `QWEN4_PORT` for a different port. Use a
separate slot directory for each Qwen4 context, vision and MTP configuration. Use `QWEN4_CTX` for a shorter
context, `QWEN4_VISION=0` for text only, or `QWEN4_MTP=1` to enable the Q4_0 draft head.

## Muse Glimmer 1.5 30B

Supply the [three matching GGUFs](../docs/s1/WEIGHTS.md#muse-glimmer-15-30b).
This profile uses dense global KV, bounded F16 local attention, host DFlash2 (7 draft tokens)
and `LLAMA_MUSE_SLOT_EXACT=1`. It supports manual save and conditional restore.
There is no automatic disk prompt cache and no setup-script download for Muse.

```sh
(umask 077 && mkdir -p deploy/s1/slots/v79/muse-1m)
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
  directory per profile. Each build key has its own `ns-<key>` subdirectory. Start v79 with an empty directory.
  Unrelated namespaces in a shared directory can be removed by cache cleanup.
- **Endpoints:** `/health`, `/metrics` (Prometheus; `disk_cache_*`), `/slots`, `GET /disk-cache`, the webui at `/`.
