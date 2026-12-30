# Hy4.1 Flash T2 on a dedicated gfx1151

This optional experiment uses Radiance 2.14.0 with the
[HIP plug-in](../hy41-gfx1151/README.md) and a separate
[AVX2 packing build](../hy41-gfx1151/pack/README.md). For that build,
prepare the [FFmpeg SDK](../port/README.md) first.
The [Compose example](docker-compose.hy41-t2-gfx1151-packed.yml) has no host network,
published port, slot mount or startup policy. Its API is reachable inside the
container. Qwen3.8 remains the default. The Vulkan Hy4.1 server uses GGUF
and has a [separate setup](../../hy41/README.md).

The [original profile](docker-compose.hy41-t2-gfx1151.yml) is preserved
for engine comparisons. It uses a nominal 80 GiB budget and no host
packing executable. The reference request timed out after 90 seconds
when using stock host packing and a 76 GiB budget. Use the packed
profile below for the follow-up experiment. Compose only renders the
configuration and manages the test container. It does not enforce the host
checks, model hashes or GPU admission policy.

## Acceptance result

On 30 December 2026 the packed AR test on gfx1151 produced the expected
answer, “Москва”, after 13.063 s to the first token and 13.922 s in total.
Both the load and disk paths verified the AVX2 output against the original
layout. Token accounting failed the acceptance criterion. The templated
input yielded 39 tokens through `/tokenize`, while inference reported 42.
The test requires a difference of at most one. It stopped before DFly3
generation and the quality panels. This profile remains experimental.

The isolated test harness used the same image, executable, plug-in and
configuration. It passed YAML through tmpfs. The Compose example below
mounts YAML read-only and adds a health check.

## Inputs

* Download the single **T2** file from the
  [pinned author revision](https://huggingface.co/AlwaysFartin/Hy4.1-Flash-Unc-IQR4-W4NL-ENGFP8-DFly/tree/dbebfaa14bb7baa5a982efe19b60418e62ff2369)
  under the terms of that repository. Its length is 152,103,153,664 bytes.
  Use an NVMe filesystem supporting direct I/O.
* Build libhy1151.so and run the numerical probes in the
  [build guide](../hy41-gfx1151/README.md). Only use a build verified
  against the pinned source and the expected device. Use a private build
  directory and run the HIP build in a subshell with `umask 022` so UID
  65532 can execute the mounted device probes and read the plug-in.
  The digest below
  identifies the tested toolchain output. Investigate any mismatch before use.
* The test GPU was an AMD Radeon 8060S with 128 GB unified system memory
  and a 108 GiB GTT limit. The packed configurations budget 76 GiB of GPU memory,
  8 GiB for host data, and 10 GiB of headroom. The expert tier can issue
  substantial disk reads. The Docker memory limit does not cover all GPU
  allocations.
* Require an idle, dedicated device. Keep other models and GPU jobs stopped.
  Reserve the device and monitor host memory, pressure and GPU consumption
  throughout the run. A preflight sample covers launch conditions only.

Run the commands below from this directory. Set `T2_CORE`, `T2_RAD` and `T2_PLUGIN`
to absolute file paths. UID 65532 must be able to read each mounted file.
All four binds are read-only. The executable needs mode 0755. Set the
configuration and model to 0644 in private directories.
Keep `RADIANCE_HOME=/opt/radiance/share/radiance` in the packed service.
Without it the separately compiled executable looks under `/usr/local`
and misses the image's kernel directory.
The [AR configuration](hy41-t2-gfx1151-d0-76g.yaml) and
[DFly3 configuration](hy41-t2-gfx1151-d3-76g.yaml) use one 8,192-token session,
INT8 KV and batch 128. Test AR before selecting DFly3.

```bash
set -euo pipefail
export T2_RAD=/absolute/path/Hy4.1-Flash-Unc-IQR4-W4NL-ENGFP8-DFly-T2.rad
export T2_PLUGIN=/absolute/path/libhy1151.so
export T2_CORE=/absolute/path/radiance-t2
export T2_DRAFT=0
export RENDER_GID=$(stat -c %g /dev/kfd)
test "$(stat -c %g /dev/dri/renderD128)" = "$RENDER_GID"
test "$(cat /sys/module/amdgpu/parameters/cwsr_enable)" = 1
image=stilldeadcode/radiance@sha256:4ffffc0fc6415aedb17a276ee1eb28c2e49bb73b7756714040c02ae59ef571b2
docker pull "$image"
printf '%s  %s\n' 29e08a73c40c26c9b9f8e44e0740040ec6ae6c577032cbc524d09e1b34a1624c "$T2_CORE" | sha256sum --check
test -x "$T2_CORE"
printf '%s  %s\n' 27e8959caf1262d120b6b8c1c4100c50d591c89d5eae5e8dba685e63bef9ff85 "$T2_RAD" | sha256sum --check
printf '%s  %s\n' 7e77211cf50f30b66029c05608efc35285e13e4a3ed1be4643026d3d1c5a30c3 "$T2_PLUGIN" | sha256sum --check
sha256sum -c configs.sha256
compose=(docker compose --env-file /dev/null -f docker-compose.hy41-t2-gfx1151-packed.yml --profile gfx1151)
"${compose[@]}" config --quiet
owners=$("${compose[@]}" ps --all -q)
test -z "$owners"
```

On the test system the admission checks included GTT usage at most 256 MiB,
MemAvailable at least 102,400 MiB, FREEPLUS at least 114,688 MiB, SwapFree at least
9,216 MiB and memory PSI full avg10 below 10%. FREEPLUS is the sum of
MemFree, active and inactive file pages, and SReclaimable. During execution
watch for a GPU reset or allocation errors. Stop if GTT exceeds 104,448 MiB,
either memory figure drops below 10,240 MiB, SwapFree drops below 9,216 MiB
or full avg10 reaches 15%. Keep the original operation and recovery procedures
on any machine already serving customers.

## Local smoke test

The following example assumes the same shell, checked variables and a
reserved idle device. The client runs inside the isolated container. Set
`T2_DRAFT=3` for a separate DFly3 run after stopping the AR service.

```bash
"${compose[@]}" up -d --no-build --pull never --no-recreate --wait --wait-timeout 450
"${compose[@]}" exec -T radiance curl -q --noproxy '*' -fsS --max-time 10 http://127.0.0.1:18081/v1/models
"${compose[@]}" exec -T radiance curl -q --noproxy '*' -fsS --max-time 300 \
  -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:18081/v1/chat/completions <<'JSON'
{"model":"hy41","temperature":0,"max_tokens":32,"messages":[{"role":"user","content":"Как называется столица России? Ответь одним словом по-русски."}],"chat_template_kwargs":{"enable_thinking":false}}
JSON
```

After the test, stop the project you created, including after any startup
failure. Check `docker compose ps` and the GPU allocation before the next run.

```bash
"${compose[@]}" stop radiance
"${compose[@]}" rm -f radiance
```
