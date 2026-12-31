# Radiance on Radeon 8060S

These Linux amd64 examples run **Radiance 2.14.0** using ROCm
on gfx1151. The default executable in the same image is still the Vulkan
llama.cpp server. Each example starts one separate local API with its own
in-memory prefix cache. Leave the GGUF service and other GPU jobs stopped
while using this GPU. No host files are writable in the container.

The test host has a Ryzen AI Max+ 395, 128 GB of unified memory, a 108 GiB
GTT limit, a working amdgpu/KFD stack and local NVMe storage. The configs
budget 8 GiB for host data and 10 GiB of headroom. The nominal GPU budget
is 80 GiB except for 1M, which requests 88 GiB. With 108 GiB of GTT,
Radiance derives a 20 GiB reserve from that setting. The measured plan
used 62.01 GiB for weights and 14.24 GiB for KV. The setup script requires
100 GiB available and 112 GiB free plus file pages and reclaimable slab
for this profile. Wait for the previous service to release its memory.
They assume access to `/dev/kfd` and `/dev/dri/renderD128` through the same
supplementary group. Check those permissions first. Other devices, memory
budgets and all alternative weights require their own validation.

v85 keeps this gateway and its original binaries. Use `LLAMA_S1_LONG_IMAGE`
for the 1M profile or `LLAMA_S1_IMAGE` for the others. The optional
[isolated text server](../rad1/README.md) has its own profiles and port.

## Pick a profile

Choose the exact model file from the linked revision. Check the author's
terms before use. The [checksums](MODELS.sha256) cover the model bytes,
including the hybrid and draft data stored in each file. No model is included.

| Compose profile | API model | Context | Weight source | Draft |
|---|---|---:|---|---|
| [Qwen3.8 Flash-Next](docker-compose.qwen38-radiance-uncensored.yml) | `flashnext` | 262,144 | [IQR V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-uncensored-iqr-v4/tree/f2a1cd87884dd2df2787c7d9efb8005b13f6a6da) | MTP5 |
| [Qwen3.8 Flash-Next long](docker-compose.qwen38-context-radiance-uncensored.yml) | `flashnext` | 1,048,576 | Same file, YaRN ×4 | MTP5 |
| [Qwen4 35B-A3B](docker-compose.qwen4-radiance-uncensored.yml) | `qwen4` | 131,072 | [IQ4R V4](https://huggingface.co/davetha/Qwen4-35B-A3B-Uncensored-Radiance-IQ4R-V4/tree/7b6df038e8243f207b3dc18af97fcfdc42a244b4) | MTP2 |
| [Muse Glimmer 1.5](docker-compose.muse-radiance-uncensored.yml) | `muse` | 131,072 | [IQ4R](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-Uncensored-IQ4R-Radiance/tree/df0b82767aca7d5286ff2bdcd98849cf23711014) | DFlash2, 15 |
| [Qwen3.8 27B](docker-compose.qwen38-27b-radiance-uncensored.yml) | `qwen3827b` | 131,072 | [IQ8R](https://huggingface.co/StillDeadcode/qwen3.8-27b-uncensored-iq8r/tree/9d31db83adae9b2c1d32c5a90545dcce25fa2f77) | DFlash2, 7 |
| [Qwen3.6 35B-A3B](docker-compose.qwen36-a3b-radiance.yml) | `qwen36` | 131,072 | [IQ8R, standard](https://huggingface.co/StillDeadcode/qwen3.6-35b-a3b-iq8r/tree/38301fafc3e711759dfd207b995cddda874a54b9) | MTP2 |
| [DeepSeek V4.1 Flash 1214](docker-compose.deepseek-v4.1-flash-1214-radiance-uncensored.yml) | `deepseek41` | 8,192 | [RAD1](https://huggingface.co/bakon3/DeepSeek-V4.1-Flash-1214-Uncensored-Radiance/tree/cf9e2fdfe3ea0f0d5461611aa71068e291194dc5) | None, [additional build](port/README.md) |

Use the Uncensored variants except where marked standard. The default is the 1M Flash-Next profile. Use the native 262,144-token
profile for shorter prompts. In direct synthetic retrieval tests
the 262,080- and 1,048,512-token prompts each returned three correct
values. Cold wall time was about 205 and 990 seconds respectively. A
shorter API and browser smoke test covered each production gateway.
This checks specific prompts and does not establish accuracy on arbitrary
long tasks.

## Separate experiment for Hy4.1 Flash T2

The [gfx1151 plug-in](hy41-gfx1151/README.md) provides 15 HIP operations for
Hy4.1 attention, gating, Engram and DFly selection. The
[isolated example](experimental/README.md) uses a separate upstream image
and a read-only plug-in mount. It has no WebUI or host port. Use the
[GGUF profiles](../hy41/README.md) to run this family with llama.cpp.

Build the plug-in and probes in a private directory. For containers
running as UID 65532, check that `libhy1151.so` is readable and that
`device-test` and `device-layer` are readable and executable. If your
umask is 077, use `umask 022` in the build subshell. Keep the parent
directory private and mount only the required artifacts read-only.

## Run locally

For the default 1M profile, run `deploy/s1/setup-brain.sh --dry-run`,
then `deploy/s1/setup-brain.sh`. This downloads and verifies the weights
unless you point `RAD_MODEL` at a local copy. To select the native
alternative, run `BRAIN_CTX=256k deploy/s1/setup-brain.sh`. Both commands
require an idle GPU and at least 9 GiB of free swap. The 1M profile
requires 102,400 MiB available and 114,688 MiB of free plus reclaimable
memory. The native profile requires 106,496 MiB available.
Use a dedicated GPU host. The scripts do not stop another service.
For manual deployment use the following procedure.

From the repository root, replace the example path with an absolute
path. The model and config must be readable by UID 65532 in the container.
For DeepSeek, also export the two [compiled file paths](port/README.md).
Use Docker Compose v2.

```bash
export RAD_MODEL=/srv/models/qwen3.8-next-flash-uncensored-iqr-v4.rad
export RENDER_GID="$(stat -c %g /dev/dri/renderD128)"
test "$RENDER_GID" = "$(stat -c %g /dev/kfd)"
manifest="$PWD/deploy/radiance/MODELS.sha256"
(cd "$(dirname "$RAD_MODEL")" && grep -F "  $(basename "$RAD_MODEL")" "$manifest" | sha256sum --strict -c -)
file=deploy/radiance/docker-compose.qwen38-context-radiance-uncensored.yml
docker compose -f "$file" config --quiet
docker compose -f "$file" pull
docker compose -f "$file" up -d --wait --wait-timeout 420
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"flashnext","messages":[{"role":"user","content":"What is 23 + 19?"}],"max_tokens":64}'
```

Open `http://127.0.0.1:8000/`. The loopback port provides **no authentication**.
Keep it private. The API supports chat completions, tokenization and
template rendering. The [gateway](../../tools/radiance-gateway/gateway.go)
does not execute tools. Applications handling tool calls must authorize
and deduplicate side effects, including retries with new call IDs. Use
the GGUF profiles if you rely on server-side tools or persistent slots.

The request body limit is 32 MiB. Default timeouts are 10 minutes for
upstream POST headers and 30 minutes total. For 1M use the long Compose
file, its unmodified YAML and `v85`. It allows up to 40 and 45
minutes respectively for chat only. Configure client timeouts accordingly.
DeepSeek and the largest Flash-Next weights can read heavily from disk.
A warm prefix hit and a cold request can take very different times.

Wait for the final client to finish before stopping or changing the profile.

```bash
docker compose -f "$file" down
```
