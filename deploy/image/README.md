# Build and verify the v84 images

The [Vulkan Dockerfile](../../.devops/vulkan.Dockerfile) keeps its
original default target. To build **Radiance 1M**, select `s1-v84-long-r1`.
For the [native alternative](../radiance/README.md), [Hy GGUF](../hy41/README.md)
and existing profiles select `s1-v84`. Run from a clean checkout with
Docker BuildKit, Git, network access to the pinned sources and enough
disk and memory for a full Vulkan compile.

```bash
set -eo pipefail
git archive HEAD | docker build --platform linux/amd64 --target s1-v84-long-r1 \
  -f .devops/vulkan.Dockerfile -t llama-s1:v84-long-r1-local -
export LLAMA_S1_LONG_IMAGE=llama-s1:v84-long-r1-local
deploy/s1/setup-brain.sh --dry-run
git archive HEAD | docker build --platform linux/amd64 --target s1-v84 \
  -f .devops/vulkan.Dockerfile -t llama-s1:v84-local -
export LLAMA_S1_IMAGE=llama-s1:v84-local
```

* `s1-v82` builds the main llama.cpp server and keeps DeepSeek as
  described below. `s1-v83` builds Hy from the exact `s1-hy41` commit
  and tree and runs CPU architecture tests. The UI comes from the same
  source checkout as the main server.
* `s1-v84` adds the pinned 2.14.0 Radiance runtime and the
  [MIT gateway](../../tools/radiance-gateway/). `s1-v84-long` replaces
  just that gateway with the [deadline patch](gateway-long.patch).
  `s1-v84-long-r1` accepts the [additional 1M configuration](gateway-long-r1.patch)
  for shared GPU memory. Each target tests the Go code offline and checks
  the executable digest.
  The optional [DS41 build](../radiance/port/README.md) is external.
* The [published amd64 manifests](../../docs/s1/RELEASE-NOTES.md#v84)
  identify the measured payloads. These recipes build from source.
  Compiler, UI, version data and resulting image digests can differ.
  The default image entry point is the main llama.cpp server in all cases.

## Historical v82 build

The `s1-v82` target in the [Vulkan Dockerfile](../../.devops/vulkan.Dockerfile)
builds the main server from this checkout for Linux amd64. It replaces seven
files in `/app` on the [v81 image pinned by digest](../../docs/s1/RELEASE-NOTES.md#v81).
The CPU backends and the independent DeepSeek V4.1 installation come from v81.
The existing `s1-server` target still builds a [standalone image](../README.md#the-image).

Run these commands from a clean checkout containing v82. BuildKit needs network
access for the pinned base image, Ubuntu and Node images, packages and npm.
Compilation and tests run offline. No weights or GPU are required.

```sh
git archive HEAD | docker build --platform linux/amd64 --target s1-v82 \
  -f .devops/vulkan.Dockerfile -t llama-s1:v82-local -
docker run --rm --network none --no-healthcheck llama-s1:v82-local --version
docker run --rm --network none --no-healthcheck --entrypoint /opt/deepseek41/llama-server \
  llama-s1:v82-local --version
export LLAMA_S1_IMAGE=llama-s1:v82-local
```

Leave `BUILD` unset for [setup](../README.md). Use a separate `SLOTS_DIR` for the local
build. The compiler builds Vulkan with one job. Add `--build-arg S1_BUILD_JOBS=1`
to use one job for the rest as well. The build runs `test-memory-admission`,
`test-device-lost` and `test-cache-compat-key` before checking the linked libraries.

The local server reports `ffb9df672-s1-v82-source`. This recipe rebuilds the same
engine sources with a locally generated WebUI. Revision metadata, UI bytes and
compiler packages can differ from the measured build, so the binaries and
image digest can differ too.

## Verify the measured v82 runtime

Use [the seven-file manifest](v82.sha256) only with the measured candidate
(`ffb9df672-s1-v82`). Set `image` to its trusted local reference. The inherited
DeepSeek files have their own [v81 manifest](measured.sha256).

```sh
docker run --rm --network none --no-healthcheck -i --workdir /app \
  --entrypoint sha256sum "$image" -c - < deploy/image/v82.sha256
docker run --rm --network none --no-healthcheck -i --workdir /opt/deepseek41/bin \
  --entrypoint sha256sum "$image" -c - < deploy/image/measured.sha256
```

## Running DeepSeek V4.1 from the v81 image

The default entry point remains `/app/llama-server` for Qwen and Muse. The
DeepSeek server has its own launcher and libraries. Pass absolute paths to it.
The launcher changes directory to `/opt/deepseek41/bin` before starting the
server. Use a separate container and separate storage for each engine.

## Inspect the release without weights or a GPU

```sh
image=vahpetr/llama-cpp-s1-fork:v81
docker pull --platform linux/amd64 "$image"
docker run --rm --network none --no-healthcheck --entrypoint /opt/deepseek41/llama-server "$image" --version
docker run --rm --network none --no-healthcheck --entrypoint /opt/deepseek41/llama-server \
  -e VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json -e GGML_VK_VISIBLE_DEVICES=0 \
  "$image" --list-devices
docker run --rm --network none --no-healthcheck -i --workdir /opt/deepseek41/bin \
  --entrypoint sha256sum "$image" -c - < deploy/image/measured.sha256
```

The device check explicitly selects Lavapipe, Mesa's software Vulkan
implementation. It should report `Vulkan0: llvmpipe`. A CPU device is
normally hidden from the Vulkan list. Leave both overrides out of a
hardware deployment.

[The manifest](measured.sha256) covers the nine server binaries from the
measured Linux amd64 build and Ubuntu's [libshaderc1](https://packages.ubuntu.com/resolute/amd64/libshaderc1)
version 2026.1-1. The image keeps that library private to the DeepSeek
engine. See `/opt/deepseek41/share/doc/` for the license text and notices,
including [glslang and SPIRV-Tools](https://github.com/vahpetr/llama.cpp-s1-fork/blob/e73911744248162d8e3eb85e1a0ec695f29cc34e/licenses/LICENSE-shaderc). The launcher clears `LD_PRELOAD`, `LD_AUDIT`
and `GGML_BACKEND_PATH` and sets `LD_LIBRARY_PATH` for this process only.
The two servers use different versions of the GGML and llama libraries.
Do not mix their plugin paths.

## Build from the public DeepSeek source

From the repository root, use BuildKit on an amd64 Linux machine.

```sh
docker build --platform linux/amd64 -t llama-s1:v81-local deploy/image
docker run --rm --network none --no-healthcheck llama-s1:v81-local --version
docker run --rm --network none --no-healthcheck --entrypoint /opt/deepseek41/llama-server \
  llama-s1:v81-local --version
```

The [Dockerfile](Dockerfile) starts with Ubuntu 26.04 build tools. It fetches
[the pinned public commit](https://github.com/vahpetr/llama.cpp-s1-fork/commit/e73911744248162d8e3eb85e1a0ec695f29cc34e)
and uses the [v80 amd64 image](../../docs/s1/RELEASE-NOTES.md#v80) by digest
for the final stage. Network access is needed for base images, GitHub and
Ubuntu packages. Compilation and checks run with the network disabled.
There is no model download.

[The build script](build-deepseek41.sh) checks the source tree, exports a
headless source subset and links the packaged Shaderc library using
[an imported CMake target](system-shaderc.cmake). After that replacement,
the sorted SHA-256 manifest of the 2,846 files under `/src` must hash to
`a94636695c9fb2fa1a95cd4bfcbc882135cfddbe3b0d72ea0fe68cfb2a391904`.
The script checks the empty UI tables, CPU cases, Vulkan software graphs
and scheduler reservations on Lavapipe, MoE policies and attention masks.
The final stage checks dynamic linking against v80.

The release binaries report build 0 and commit
`41a7f3c68c01af07d5be88a5887908484c647523` from the measured build.
The public build reports `e73911744248162d8e3eb85e1a0ec695f29cc34e`.
The two histories have the same tree
`259215dbb53b985c3df5bc55e36cbcc92c9defc6`.
Embedded build information, compiler and distribution package updates can
change the binaries. The release manifest applies only to the distributed
build.

## Model limits

See the [reader and device notes](https://github.com/vahpetr/llama.cpp-s1-fork/blob/e73911744248162d8e3eb85e1a0ec695f29cc34e/docs/s1/DEEPSEEK41.md)
and [expert cache policies](https://github.com/vahpetr/llama.cpp-s1-fork/blob/e73911744248162d8e3eb85e1a0ec695f29cc34e/docs/s1/MOE_POLICY.md)
before loading a model. The sparse attention profile needs the appropriate
Vulkan driver, storage layout and memory budget. Loading a model on the same
GPU as an active Qwen or Muse server can exhaust shared memory.

The [optional Vulkan KV modes](../../docs/s1/KNOBS.md#v81) change numerical
precision. The release profiles leave them disabled. The short comparison
in the [release notes](../../docs/s1/RELEASE-NOTES.md#v81) covers a single
prefix. It cannot establish long-context accuracy or throughput.
