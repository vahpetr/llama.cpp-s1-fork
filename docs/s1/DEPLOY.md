# Deploying the s1 brain and 780M hands

For the optional v88 image, choose `LLAMA_S1_IMAGE=vahpetr/llama-cpp-s1-fork:v88`
for GGUF templates that accept this setting. The existing Compose
defaults remain pinned. Use [separate instructions](../../deploy/rad1/README.md#qwen4-vision)
for the direct Qwen4 Vision service on gfx1151. Keep the active profile
and its data until you have verified the new image and rollback path.

The s1 default is [Qwen3.8 Flash-Next Radiance 1M](../../deploy/radiance/README.md)
via `deploy/s1/setup-brain.sh`. Choose `BRAIN_CTX=256k` for native context.
Stop the old profile using its original Compose file before starting
another. Keep the old image, weights, checkout and slot files available.
The [Hy4.1 server](../../deploy/hy41/README.md) is a separate Vulkan option.

For the fork's text-only RAD1 engine use [explicit profile selection](../../deploy/rad1/README.md).
Keep the GPU idle before switching. The ordinary setup starts the original gateway.

The remainder covers GGUF with `BRAIN_MODEL=qwen38`, `BRAIN_MODEL=qwen4`
or the 780M hands. [Quick setup](../../deploy/README.md).

| box | profile | compose file | image | context | GTT after load |
|---|---|---|---|---|---|
| s1: Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB | Qwen3.8 brain, 1M | `deploy/s1/docker-compose.brain-1m.yml` | `:v86` | 1 048 576, 1 slot | 104 538 MiB on v73 (needs the 108 GiB GTT setting) |
| s1 | Qwen3.8 brain, 524k | `deploy/s1/docker-compose.brain-524k.yml` | `:v86` | 525 312, 1 slot | not measured on v73 |
| s1 | native Qwen4 | `deploy/s1/docker-compose.brain-qwen4-1m.yml` | `:v86` | 1 048 576, 1 slot | — |
| s1 | Muse Glimmer 1.5 30B | `deploy/s1/docker-compose.brain-muse-1m.yml` | `:v86` | 1 048 576, 1 slot | — |
| balkon: Ryzen 9 7940HS + Radeon 780M (gfx1103), 96 GB | hands | `deploy/balkon/docker-compose.hands.yml` | `:v86k` | 917 504 pool, 5 slots | not measured on v73 |

## 1. Images

The GGUF defaults refer to `vahpetr/llama-cpp-s1-fork` on Docker Hub.
See [local builds](../../deploy/image/README.md) and [digests](RELEASE-NOTES.md#v86).

| tag | use | revision |
|---|---|---|
| `:v86` / `:v86k` | GGUF brain and hands, Hy4.1 and Radiance | `ffb9df672-s1-v82` and the v81 DeepSeek server |
| `:v81` / `:v81k` | brain / hands, plus the separate [DeepSeek server](../../deploy/image/README.md) | `9ee558671` and [`e73911744`](https://github.com/vahpetr/llama.cpp-s1-fork/commit/e73911744248162d8e3eb85e1a0ec695f29cc34e) |
| `:v80` / `:v80k` | previous public brain / hands | `9ee558671` |
| `:v79` / `:v79k` | historical brain / hands | `a9384e453` |
| `:v78-qwen4` | previous Qwen3.8 and Qwen4 brain profiles | `ffb9df672` |
| `:v77` | historical Qwen3.8 brain | `ba604efa9` (`p16f-tool-limits`) |
| `:v77k` | historical hands (780M) (the same image as `:v77`) | `ba604efa9` |
| `:v75` / `:v75k` | rollback (same disk-cache key, same compose files; v76 has no tag) | `4a55d9173` |

**Before switching to v86.** Keep the earlier profiles and data for [rollback](#5-rollback).
All profiles default to loopback. Set `LLAMA_S1_BIND` for Flash-Next or the 780M hands,
`QWEN4_BIND` for Qwen4 and `MUSE_BIND` for Muse to a trusted interface IP when required.
The old wildcard binding exposes the entire HTTP API. Restrict network access to trusted clients.
Direct Compose users must create the [private slot directory](../../deploy/README.md#storage)
before running `up`. The 1M Flash-Next profile also requires the
[GPU counter export and sparse KV headroom](../../deploy/README.md#sparse-kv-on-the-1m-flash-next-profile).
The setup scripts prepare the directory and detect the counter for the selected profile.

For a local Qwen and Muse build, stream a Git archive to the `s1-server` target from `.devops/vulkan.Dockerfile`.
This keeps local weights and saved slots out of the build context. Pull the pinned image to use the
distributed runtime. [Build instructions](../../deploy/README.md#the-image)

## 2. s1 Qwen3.8 Flash-Next

1. **Host.** Apply [HOST-TUNING.md](HOST-TUNING.md), section s1: `ttm.pages_limit=28311552 ttm.page_pool_size=28311552`
   (108 GiB GTT), `amd_iommu=off`, `amdgpu.lockup_timeout=600000`, the dirty-page caps and swap. Reboot and check
   `cat /sys/bus/pci/devices/<bdf>/mem_info_gtt_total`. The driver may report less than the
   configured 110592 MiB. The v80 test host reported 110240 MiB. The 1M setup warning
   uses the requested 109216 MiB bar plus its 1024 MiB margin. If the measured total is
   lower, consider the 524k profile before starting the server.
2. **Checkout.** `git clone -b s1-public https://github.com/vahpetr/llama.cpp-s1-fork && cd llama.cpp-s1-fork` (branch `s1-public`).
3. **Dry run.** `BRAIN_MODEL=qwen38 deploy/s1/setup-brain.sh --dry-run` prints every step, file and size. About 160 GB free disk is needed for the
   weights (the target comes as three 40 GB parts that the script appends one by one).
4. **Run.** `BRAIN_MODEL=qwen38 deploy/s1/setup-brain.sh`: checks docker, the Hugging Face CLI, disk, GTT and the Vulkan device, downloads and
   sha256-checks the weights ([WEIGHTS.md](WEIGHTS.md)), selects the image, starts the compose file, waits for `/health` (the first
   start pre-reads the 33 GiB PLE range) and runs the smoke checks below. For the 524k profile:
   `BRAIN_CTX=524k deploy/s1/setup-brain.sh`.
5. **By hand** instead: put the files into `deploy/s1/models/`, export [`LLAMA_GTT_USED_PATH`](../../deploy/README.md#sparse-kv-on-the-1m-flash-next-profile), create `deploy/s1/slots/v86/brain-1m` with mode 0700, then
   `docker compose -f deploy/s1/docker-compose.brain-1m.yml up -d`. `MODELS_DIR`, `SLOTS_DIR` and `LLAMA_S1_IMAGE` override
   the defaults.
6. **Admission bar.** Compose defaults to `LLAMA_GTT_ADMISSION_MIB=109216`.
   With a known GPU total, brain setup uses the smaller of 109216 and GTT total minus
   1024 MiB on sparse 1M Flash-Next. Dense profiles use total minus 3424 MiB.
   The separate host reserve applies only to sparse KV. Check the [memory requirements](../../deploy/README.md#sparse-kv-on-the-1m-flash-next-profile)
   and confirm the selected GPU counter is readable inside the container.

What to expect on v73 (1M profile): GTT 104 538 MiB after load, up to 105 364 MiB over a full 1M fill; the admission bar on my
host is 109 216 MiB. Measured speeds: [BENCHMARKS.md](BENCHMARKS.md).

### Native Qwen4-35B-A3B

Stop the active brain profile before starting another model on the same GPU. From the repository root:

```sh
BRAIN_MODEL=qwen4 deploy/s1/setup-brain.sh --dry-run
BRAIN_MODEL=qwen4 deploy/s1/setup-brain.sh
```

The script fetches three Q4_K_M shards and the Q8_0 projector, verifies their SHA-256 hashes and
starts a single native 1,048,576-token slot at `http://127.0.0.1:8000`. Choose a different port
with `QWEN4_PORT` or a shorter context with `QWEN4_CTX` (tokens).
Set `QWEN4_VISION=0` for text only or `QWEN4_MTP=1` to fetch and enable the Q4_0 draft head.
For a manual start, place the [weights](WEIGHTS.md#qwen4-35b-a3b) under
`deploy/s1/models/qwen4-35b-a3b/` and run:

```sh
(umask 077 && mkdir -p deploy/s1/slots/v86/qwen4-1048576-v1-mtp0)
docker compose -f deploy/s1/docker-compose.brain-qwen4-1m.yml up -d --wait
curl -fsS http://127.0.0.1:8000/health
```

The target GGUF provides the Qwen4 chat template, RoPE settings and sparse-attention ratios.
Qwen4 stores slots and prompt-cache entries separately by context, vision and MTP setting.
See the [Qwen4 input settings](../../deploy/README.md#by-hand) before changing any of them.
In particular, structured chat treats input spans as ordinary text and preserves control tokens
emitted by the template. Do not rely on that behavior to authorize tool calls.
To return to Flash-Next, run `docker compose -f deploy/s1/docker-compose.brain-qwen4-1m.yml down`,
then start the 1M or 524k Flash-Next profile. Each model retains its own slot files.

### Muse Glimmer 1.5 30B

Use the [manual Compose profile](../../deploy/README.md#muse-glimmer-15-30b) with
[three matching files](WEIGHTS.md#muse-glimmer-15-30b). Check the host settings first.
There is no automatic download or model conversion in this profile.

## 3. balkon: the 780M hands

1. **Host.** [HOST-TUNING.md](HOST-TUNING.md), section balkon: GTT 78 GiB, `amd_iommu=off`.
2. **Run.** `bash deploy/balkon/setup-hands.sh --dry-run`, then `bash deploy/balkon/setup-hands.sh`. It downloads SC117's IQ3_S shards,
   re-encodes the BF16 hyper-connection weights and the LM head to Q8_0 with `tools/s1/gguf_hc_q8.py` (CPU, a few minutes),
   checks the result's sha256, selects the image and starts the compose. Allow about 150 GB free. `PRUNE=1` deletes the
   59 GB of sources after a verified re-encode.
3. The hands compose runs five slots on one 917 504-cell pool and leaves the sparse MTP draft and the graph cache off. Top-k v3
   and GDN replay default off on gfx1103.

## 4. Upgrading

**To v86.** Drain requests and stop the old server using its old Compose file.
Keep that checkout and the existing GGUFs, caches and manual saves. Use `SLOTS_DIR` as the
parent of the [versioned directories](../../deploy/README.md#storage). The v86 directories
start cold. Do not copy older slot files there or use `--cache-disk-adopt` across this upgrade.
Select the desired v86 image, start only one profile, then check `/health`, `/props` and a
short chat. Confirm `/disk-cache` only on profiles using the disk cache.

### Historical procedures for older releases

**From v77 to the v78 Qwen-capable brain.** Stop the running brain, keep its weights and slot
directory, and run the setup command for the chosen model. For Qwen3.8, keep the same context
and auxiliary GGUFs when reusing slots. Check `GET /disk-cache` for the namespace actually
opened by the server. Native Qwen4 starts with its own cache.

**Historical upgrade to v77 from v60–v76: same disk-cache key.** Pull `:v77` and recreate the container with the v77 compose files (or set
`LLAMA_S1_IMAGE=vahpetr/llama-cpp-s1-fork:v77` with your compose). Stored conversations stay readable; no adopt step. The v77
composes (= the v75 ones with the new tag; the v76 / v77 flags `--cache-align-bytes`, `--tools*` stay at their defaults) carry `LLAMA_SPEC_OVERLAP=1`, `--cache-disk-async 1024`, `--cache-disk-incr`, `--chat-template-file` with the
`models/templates/` mount and, on the brain, `--drift-guard off` (none of them is in the disk-cache key).
If your compose has adopt lines for an older namespace, keep them.

**From v59 or older: the key changes.** The state format changed in v60, so v60 and later start with an empty namespace
(`DIR/ns-<key>` under `--cache-disk DIR`). A namespace that is not adopted is deleted once it is idle past
`--cache-disk-ttl-days` or once foreign namespaces exceed half of `--cache-disk-gib`. To keep it:

1. Before stopping the old server, note its key: `curl -s http://127.0.0.1:8000/disk-cache | python3 -c 'import sys, json;
   print(json.load(sys.stdin)["key"])'` (or the `ns-<key>` directory name, 16 hex digits).
2. In the **older** compose, uncomment the two `--cache-disk-adopt` lines and put that key there. Keep the same model, draft and projector
   files: adoption is refused when the files, context size or KV types differ.
3. Switch, then check `GET /disk-cache`: `adopt` lists the old key with its `n_entries`. The old namespace is opened read-only;
   text conversations load, conversations with images are re-prefilled once, raw v59 slot files are refused.
   `LLAMA_LEGACY_UNMARKED=0` refuses every pre-v60 state.

## 5. Rollback

**From v86.** Drain new traffic. For Flash-Next 1M export the [GTT counter](../../deploy/README.md#sparse-kv-on-the-1m-flash-next-profile)
in the calling shell even when running `docker compose down`. Setup only exports variables to
its child processes. Stop the current container with its matching Compose file.
Return to your previous checkout and pinned image with the original storage and template mounts.
For the previous release use the [v85 files](https://github.com/vahpetr/llama.cpp-s1-fork/tree/7d9588f0ff18db3b942e73a6158f57f7339aefa8)
and the pinned [v85 and v85k images](RELEASE-NOTES.md#v85). Restore
`LLAMA_S1_IMAGE` and `LLAMA_S1_LONG_IMAGE` with the original `v85/` GGUF
directories. The direct profiles use the matching `/opt/rad1/serve` entry
point. Drop any `serve-history` override before returning to v85.
Leave the new `v86/` data untouched.

To return to v81 use the [v81 deployment files](https://github.com/vahpetr/llama.cpp-s1-fork/tree/9801101cb428df50ffd771d73ded45ca7ec00be4)
with the [pinned v81 runtime](RELEASE-NOTES.md#v81) and the original `v81/` storage.
Reset any `LLAMA_S1_IMAGE` override to the previous image. Keep `v86/` and any separate
DeepSeek data untouched.

To return to v80, use the [v80 deployment files](https://github.com/vahpetr/llama.cpp-s1-fork/tree/e08283365da6637994fef53eda919dbaf6072661)
with the [pinned v80 runtime](RELEASE-NOTES.md#v80) and the original `v80/` storage.
That image only provides the main engine.

For a further rollback to [v79](https://github.com/vahpetr/llama.cpp-s1-fork/tree/s1-public-b11470-195c74c)
review the trust boundary. Its native Qwen4 example parses special tokens in user input.

### Historical rollback to v77 or earlier

Stop the Qwen4 container first if it is running. Restore the original v77 compose as well as the image
when rolling back Flash-Next. Its 1M profile keeps byte-aligned matching off when loading the projector.
This command uses the existing model, slot and template directories. From the repository root:

```sh
git show 58d10027cc8ea8b22c203aee21b2823c94f1fc7d:deploy/s1/docker-compose.brain-1m.yml |
  LLAMA_S1_IMAGE=vahpetr/llama-cpp-s1-fork:v77 docker compose --project-directory deploy/s1 -f - up -d
```

For 524k, substitute `docker-compose.brain-524k.yml` in the `git show` command.
For a historical rollback from v77 to v75, the v75 compose files and their image tags are at
`381d4d730b9250624a7d6c0d1fa8ce18b6f615ab`. The v75 and v77 Flash-Next profiles share a cache key.
For example, on the hands box:

```sh
git show 381d4d730b9250624a7d6c0d1fa8ce18b6f615ab:deploy/balkon/docker-compose.hands.yml |
  LLAMA_S1_IMAGE=vahpetr/llama-cpp-s1-fork:v75k docker compose --project-directory deploy/balkon -f - up -d
```

## 6. Smoke checks

With an active slot-save path, look for `slot_restore_if_empty.version == 1` in `/props`.
See [the v79 and v80 client contract](RELEASE-NOTES.md#conditional-slot-restore) for the request
and the required checks before using a saved state. Skip the disk-cache checks on Muse.

After any start or switch (the setup scripts run the first four):

The commands below assume the 1M Flash-Next container and local defaults. Substitute your actual name and address.

```sh
P=http://127.0.0.1:8000
curl -sf $P/health && echo healthy
curl -s $P/props | python3 -c 'import sys, json; d = json.load(sys.stdin); print("n_ctx", d["default_generation_settings"]["n_ctx"])'
curl -s $P/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Reply with one word: ready"}],"max_tokens":16,"temperature":0}' \
  | python3 -c 'import sys, json; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
curl -s $P/disk-cache | python3 -c 'import sys, json; d = json.load(sys.stdin); print(d["key"], d["n_entries"], d["adopt"])'
echo "GTT used: $(( $(cat /sys/bus/pci/drivers/amdgpu/*/mem_info_gtt_used | head -1) / 1048576 )) MiB"
docker logs llama-s1-brain-1m 2>&1 | grep -E 'headroom admission (on|disabled)'   # must say "on", never "disabled"
docker logs llama-s1-brain-1m 2>&1 | grep -E 'n_ctx *=|qsa_topk: |qsa_bias_fold: |gdn_replay: |hc_tail_fuse: |add_rms_rows: |merge plan: |prewarm_shapes: |decode_fuse: '
```

- `n_ctx` 1048576 (or 525312; the hands report 917504).
- Admission: `admission: GTT headroom admission on: bar = <N> MiB, ...` and no `headroom admission disabled` line. The
  disabled line can mean an unreadable `LLAMA_GTT_USED_PATH`. Dense KV can run without the
  server's GTT protection. The sparse Vulkan allocator checks this path independently and
  refuses to grow with an unreadable counter.
- Qwen3.8 startup lines on gfx1151: `qsa_topk: onepass on`, `qsa_topk: v3 on (... from 2 rows ...)`, `qsa_bias_fold: on`,
  `gdn_replay: on (default on gfx1151)`, `hc_tail_fuse: on`, `add_rms_rows: on`, `qwen4exp merge plan: on (default on gfx1151)`,
  `prewarm_shapes: on`, `qsa_idx_f16_decode: off`, `decode_fuse: on (GGML_VK_DECODE_FUSE, default on)`. On the 780M the merge plan, top-k v3 and GDN replay say `off (default off: not gfx1151)`. An `off` line names the reason or the environment variable that switched it off
  ([KNOBS.md](KNOBS.md)).
- GTT must stay below the admission bar. `--kv-graph-span 0` reserves the compute buffers for the full span at load, so an
  allocation error at load means the GTT limit is too small.
- Determinism: the same greedy request twice (`"temperature":0`, `"cache_prompt":false`, `"n_predict":64` on `/completion`)
  gives the same `content`. Every finished request logs one `stop processing: ... stop=<eos|limit|word|cancel>` line.
- Debug output is off: no `[spec-ids]`, `[vk-dispatch]`, `[qsa-score]` or `MISMATCH` lines unless those knobs are set.

## 7. Things that bite

- **GPU sysfs paths.** Never hard-code `/sys/class/drm/cardN/...`: the card index follows the probe order at boot and can change
  after a reboot. A stale `LLAMA_GTT_USED_PATH` disables server admission and prevents sparse KV growth. Use the PCI address
  `/sys/bus/pci/devices/<bdf>/` or `/sys/bus/pci/drivers/amdgpu/<bdf>/`; find it with `readlink -f /sys/class/drm/card*/device`.
  This covers `LLAMA_GTT_USED_PATH`, `mem_info_gtt_*` reads in scripts and `power_dpm_force_performance_level`
  ([HOST-TUNING.md](HOST-TUNING.md)).
- One model load per GPU. A second model, or a build, next to the loaded 1M brain has run the 128 GB box out of memory.
- Never point a test server at a production `--cache-disk` directory; give every experiment its own directory.
- No context shift: the model has recurrent layers. The client must compact before the window is full (the bundled webui does).
- The PLE table lives in the page cache, so `MemAvailable` is a few GiB on s1 with the brain loaded. That is expected.
