# RAD1 text and GGML on gfx1151

The v86 image keeps three separate serving paths. Running the image starts
the Vulkan GGUF server. [Ordinary setup](../radiance/README.md) runs
the original Radiance gateway on port 8000, including its media routes.
The [optional Compose file](compose.yml) here runs the fork's text-only
build of Radiance 2.14.0 on **127.0.0.1:18081**. Open `/dashboard` for
the built-in Radiance dashboard. These profiles have no API key, gateway
chat UI, media support or shared GGUF slots. Use a trusted Linux host
with that port free. Host networking gives the container access to the
host network. Keep untrusted clients away.

## Choose a profile

Supply one read-only checkpoint. The [checksums](MODELS.sha256) name the
exact files for this build. Use the [pinned Flash-Next, Qwen4, Muse and
DeepSeek revisions](../radiance/README.md#pick-a-profile), the [Hy T2
revision](../radiance/experimental/README.md#inputs) or a local Mistral
5 Nano IQ8R RTN file matching the 59,214,630,912-byte reference.
Check the model author's terms. Weights are separate.

| RAD1_PROFILE | Model and API ID | Configured limit | Settings |
|---|---|---:|---|
| `flashnext`, `flashnext-fixed` | Qwen3.8 Flash-Next IQR V4 · `flashnext` | 1,048,576 | YaRN ×4, i8 KV, confidence-based or fixed MTP5 |
| `mistral5`, `mistral5-aligned` | Mistral 5 Nano · `mistral5` | 1,048,576 | FP8 KV, two proposals, original or experimental GDP checkpoint |
| `qwen4`, `qwen4-auto` | Qwen4 35B A3B IQ4R V4 · `qwen4` | 1,048,576 | MTP2, two slots, one in flight, disk or automatic n-gram placement |
| `muse` | Muse Glimmer 1.5 IQ4R · `muse` | 1,048,576 | DFlash2, 15 proposals |
| `deepseek41` | DeepSeek V4.1 Flash 1214 · `deepseek41` | 8,192 | Disk-backed experts, no draft |
| `hy41`, `hy41-dfly` | Hy4.1 Flash T2 · `hy41` | 8,192 | Disk-backed experts, AR or three DFly2.1 proposals |

Context limits are configuration values. Actual memory headroom, accuracy
and latency depend on the prompt, hardware and model. The six model families
target one idle Radeon 8060S with 128 GB unified RAM and 108 GiB of GTT.
The engine budgets 88 GiB for Flash-Next or 76 GiB for the other models,
8 GiB for host data and 10 GiB of headroom. Disk profiles need a local
NVMe filesystem with direct I/O. Stop competing loads and check available
memory first. Compose does not reserve the GPU.

## Check without a GPU

Run Bash in the checkout root. The following example uses Mistral.
Select the corresponding file and profile together for other models.
The model must be readable by the container's UID 65532.

```bash
set -euo pipefail
export RAD1_MODEL=/absolute/path/mistral-5-nano-uncensored-iq8r-rtn.rad
export RAD1_PROFILE=mistral5
export LLAMA_S1_IMAGE=docker.io/vahpetr/llama-cpp-s1-fork:v86
manifest="$PWD/deploy/rad1/MODELS.sha256"
(cd "$(dirname "$RAD1_MODEL")" && awk -v file="$(basename "$RAD1_MODEL")" '$2 == file' "$manifest" | sha256sum --strict -c -)
offline=(docker run --rm --network none --read-only --user 65532:65532
  --tmpfs /tmp:rw,noexec,nosuid,nodev,size=128m,mode=1777
  --mount "type=bind,src=$RAD1_MODEL,dst=/model.rad,readonly")
"${offline[@]}" --entrypoint /opt/rad1/serve "$LLAMA_S1_IMAGE" "$RAD1_PROFILE" --check
"${offline[@]}" --entrypoint /opt/rad1/direct "$LLAMA_S1_IMAGE" \
  "$RAD1_PROFILE" --plan --prompt "The capital of Japan is" --generate 32
```

`--check` validates the server configuration. `--plan` also inspects the
RAD1 catalog and tokenizes the prompt. Neither proves device admission.
The [standard launcher](../image/rad1-v85) still selects the matching
binaries and plugins for each profile. The profile files live in
`/opt/rad1/profiles`. The [v86 launcher](../image/rad1-v86) adds the
optional history parser and GGML tests. All direct profiles use
`/opt/rad1` for inference.

## Start and stop one text server

After the checks above, drain requests and stop the previous service.
Set the render group for an idle GPU. Use the packaged profiles as-is.
The new process binds loopback directly and never publishes port 8000.

```bash
export RENDER_GID="$(stat -c %g /dev/dri/renderD128)"
test "$RENDER_GID" = "$(stat -c %g /dev/kfd)"
file=deploy/rad1/compose.yml
docker compose -f "$file" config --quiet
docker compose -f "$file" up -d --no-recreate --wait --wait-timeout 420
curl -q --noproxy '*' -fsS http://127.0.0.1:18081/v1/models
```

Confirm the model ID before submitting requests to `/v1/chat/completions`.
For a single prompt without a listener, stop the text server with
`docker compose -f "$file" down` first. Use the same environment and devices.

```bash
docker compose -f "$file" run --rm --no-deps --entrypoint /opt/rad1/direct \
  server "$RAD1_PROFILE" --prompt "The capital of Japan is" --generate 32
```

Drain active clients and run `docker compose -f "$file" down` with the same
environment before switching checkpoints or returning to the
[original gateway](../radiance/README.md). Wait for GPU memory to clear.
For an image rollback use the [matching checkout and profiles](../../docs/s1/DEPLOY.md#5-rollback).

## Optional chat parser

The [history parser](../../docs/s1/KNOBS.md#rad1-chat-history) skips a
redundant tokenization when a chat history ends at a verified boundary.
Keep `/opt/rad1/serve` for the standard path and for `mistral5-aligned`.
The other nine profiles support `/opt/rad1/serve-history`. With the
`offline` array above, check your chosen profile first.

```bash
"${offline[@]}" --entrypoint /opt/rad1/serve-history "$LLAMA_S1_IMAGE" "$RAD1_PROFILE" --check
```

With the regular service drained and stopped, run the alternative on
the same idle device. It uses the same model, port and profile. Run it
in the foreground and stop it once clients have disconnected.

```bash
docker compose -f "$file" run --rm --no-deps --entrypoint /opt/rad1/serve-history \
  server "$RAD1_PROFILE"
```

[Measured gains](../../docs/s1/RAD1-BENCHMARKS.md#chat-parsing-on-the-cpu)
cover host parsing only.

## Mistral GGML checks

Use the Mistral model and the `offline` array from above. The four tests
exercise direct GGML execution and automatic scheduling. Each accepts
`--self-test` for synthetic inputs, `--cpu` for a check against the scalar
reference on real weights and `--gpu` for an explicit hardware run.
Only `projection` and `expert` accept `--plan` and `--hip-plan`.

| Test | Scope in Mistral 5 Nano layer 5 |
|---|---|
| `projection` | MXFP4 matrices |
| `expert` | Two projections and clipped squared ReLU for expert 0 |
| `moe` | [Ten fixed expert IDs](../../docs/s1/KNOBS.md#rad1-ggml-selected-mistral-experts) and an ordered weighted sum |
| `route` | [Per-token top ten](../../docs/s1/KNOBS.md#rad1-ggml-mistral-router), indexed projections and weighted sum |

```bash
for test in projection expert moe route; do
  "${offline[@]}" --entrypoint /opt/rad1/ggml "$LLAMA_S1_IMAGE" "$test" --cpu
done
```

The HIP path uses the bundled gfx1151 math libraries in
`/opt/rad1/math`. The first command below stays offline. The last
explicitly uses one idle GPU and requires the device permissions and
`RENDER_GID` from the server instructions. Keep the text server stopped.

```bash
"${offline[@]}" --entrypoint /opt/rad1/ggml "$LLAMA_S1_IMAGE" expert --hip-plan
"${offline[@]}" --device /dev/kfd --device /dev/dri/renderD128 --group-add "$RENDER_GID" \
  --entrypoint /opt/rad1/ggml "$LLAMA_S1_IMAGE" route --gpu
```

These diagnostics cover selected GGML subgraphs. The text engine handles whole-model
generation. Loading a RAD1 file directly into `llama-server` remains
unsupported. Keep the matching GGML libraries together.

## Scope of the changes

* The new engine uses [integer centering](../../vendor/radiance/IMPORT.md)
  for short IQR dots and [faster numeric prompt handling](../../docs/s1/KNOBS.md#rad1-numeric-prompts).
  The latter skips unused prompt decoding for integer arrays. This
  optimization does not imply a general chat, prefill or decode speedup.
* See the [profile checks](../../docs/s1/KNOBS.md#rad1-targeted-profiles)
  for the limits of the Flash-Next and Hy comparisons. Qwen4 placements
  matched each other and differed from upstream on one tested prompt.
* **Experimental** `mistral5-aligned` selects a matched core and plugin
  with `prefill-span: 2`. A qualifying short warm tail can save a GDP
  checkpoint after 64 tokens. This path excludes explicit history cuts.
  In a [three-turn comparison](../../docs/s1/KNOBS.md#rad1-mistral-aligned-checkpoint)
  the continuation tokens changed on two of three prompts. Use
  `mistral5` for standard checkpoint behavior.
