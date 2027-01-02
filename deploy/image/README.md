# Build and verify v88

The Linux amd64 [recipe](flash-next-v88.Dockerfile) adds one layer to
the digest-pinned v86 image. It supplies the [RAD1 launcher](serve),
two executables, ten plugins, thirteen profiles, a notice and the updated GGUF
Web UI. The parent supplies the runtime loader, FFmpeg and HIP libraries.
The default GGUF server reads its UI from `LLAMA_ARG_STATIC_PATH=/opt/s1-ui-v88`.
To override it pass `--path` to llama-server. Keep the image working
directory `/app` so that the server can locate its shared libraries.
The [image receipt](runtime-v88.json) identifies the local OCI archive
before registry compression. For deployment, use the public registry
digest in the release attachment `s1-rad1.json`. Its configuration and
ordered uncompressed layer hashes must match the receipt.

The inherited Radiance licenses and notices are under `/opt/rad1/licenses`.
For FFmpeg see `/opt/radiance/runtime/doc/ffmpeg` for the upstream source,
configuration, license and LGPL text. See also [changes in v88](NOTICE-v88.md).

Use the [local build prerequisites](#full-local-build), Python 3.11+,
Node 24 with npm, Ninja, CMake and a complete gfx1151 ROCm SDK.
Supply a matching FFmpeg 8.1.3 development tree under `FFMPEG_SDK`
with headers, shared libraries and pkg-config files in `lib/pkgconfig`.
Use the following commands in Bash from the fork root. The dash skips
the optional byte comparison with an old v85 build tree.
Keep source and SDK paths free of spaces.

```bash
set -euo pipefail
out=$(mktemp -d)
export CMAKE_BUILD_PARALLEL_LEVEL=4
tool=tools/rad1-direct
for variant in cpu hip; do
  bash "$tool/build-vision-v88.sh" "$variant" - "$FFMPEG_SDK" "$ROCM_PATH" "$out/$variant"
done
bash "$tool/test-kv-prealloc.sh" "$out/cpu" "$FFMPEG_SDK" "$out/check"
(cd tools/ui && npm ci && npm run test:unit -- --run && npm run check && LLAMA_BUILD_NUMBER=s1-v88 npm run build)
python3 -IB deploy/image/package-s1-v88.py "$out/hip" tools/ui/dist "$out/context"
docker build --network none -f deploy/image/flash-next-v88.Dockerfile -t s1-v88-local "$out/context"
docker run --rm --network none --read-only --entrypoint sha256sum s1-v88-local -c --quiet /opt/rad1/v88.sha256
docker run --rm --network none --read-only --entrypoint /opt/rad1/serve s1-v88-local qwen4 --check
```

Recompile all objects together when changing the engine configuration.
Use the [Vision instructions](../rad1/README.md#qwen4-vision) to test
generation separately. Docker metadata, UI build versions and compression
can change the digest of a local rebuild.

## Release metadata

For maintainers, after the registry has accepted both immutable tags,
use a full clone at the release commit and Skopeo to create the GitHub
release attachment. Set `PUBLIC_DIGEST` to the verified registry manifest
digest, including `sha256:`. Compare it with the public digest independently
before announcing the release.

```bash
python3 -IB deploy/image/release-manifest.py v88 "$PUBLIC_DIGEST" > s1-rad1.json
sha256sum s1-rad1.json > s1-rad1.sha256
```

[The generator](release-manifest.py) reads both tags anonymously and
checks the common manifest, Linux amd64 configuration and ordered
uncompressed layer IDs against the build receipt committed at HEAD.
It does not upload data. The attachment provides paths and immutable
identifiers for client catalogs. It contains no executable commands,
model weights or local configuration. Keep a trusted copy of its hash
with the release record.

# Build and verify v86

The [Linux amd64 Dockerfile](flash-next-v86.Dockerfile) keeps the default
`/app/llama-server` GGUF server, libraries and Web UI from the public,
digest-pinned v84-long-r1 base. One layer adds the fork's RAD1 programs
under `/opt/rad1`. The standard `serve` and `direct` programs retain the
v85 behavior. [Text profiles and GGML tests](../rad1/README.md) run
separately. The new vocabulary API requires building libllama from this
checkout. The image does not run RAD1 generation through `llama_decode`.

Use the [build prerequisites](#full-local-build), a fresh checkout and
an empty work directory outside it. Run from the checkout root in Bash.
Keep the build, SDK and source paths free of spaces. Use a complete ROCm
SDK with the gfx1151 math libraries and their license files.

```bash
set -euo pipefail
export ROCM_PATH=/absolute/path/to/rocm
export CMAKE_BUILD_PARALLEL_LEVEL=2
work=$(mktemp -d)
recipe=deploy/image
bash tools/rad1-direct/build-models.sh --verify
for stage in base relink ggml; do
  bash "$recipe/build-s1-v85.sh" "$stage" "$PWD" "$ROCM_PATH" "$work"
done
LD_LIBRARY_PATH="$ROCM_PATH/lib" python3 -IB tools/rad1-direct/build-chat-history.py "$work/base" "$work/history"
for dir in base fast aligned history; do
  (cd "$work/$dir" && sha256sum --strict -c runtime.sha256)
done
python3 -IB "$recipe/package-s1-v86.py" stage --fork "$PWD" \
  --work "$work" --sdk "$ROCM_PATH" --context "$work/context"
(cd "$work/context/rad1" && sha256sum --strict --quiet -c runtime.sha256)
docker build --platform linux/amd64 --network=none -f "$recipe/flash-next-v86.Dockerfile" \
  -t llama-s1:v86-local "$work/context"
```

The [packager](package-s1-v86.py) uses the existing profile, math and
license staging code, then adds the opt-in history programs, new GGML
launcher and [notices](NOTICE-v86.md). Use only trusted build products.
The [release receipt](runtime-v86.json) records the source and file hashes
and the original, untagged OCI archive metadata. Add `--check-release`
to the staging command in a fresh context for exact file comparison.
Compiler, CPU and build metadata can change local output. BuildKit can
also serialize the same files into different layers and image history.
Use the [Docker Hub digest](../../docs/s1/RELEASE-NOTES.md#v86) for pulls.

The following checks use synthetic data without model files, a GPU or
network access. In this build keep all GGML programs and libraries
together under `/opt/rad1`. Their operation table differs from v85.

```bash
offline=(docker run --rm --network none --read-only --user 65532:65532
  --cap-drop=ALL --security-opt=no-new-privileges
  --tmpfs /tmp:rw,noexec,nosuid,nodev,size=128m,mode=1777)
"${offline[@]}" --entrypoint /opt/rad1/direct llama-s1:v86-local --self-test
"${offline[@]}" --entrypoint /opt/rad1/serve-history llama-s1:v86-local qwen4 --check
for graph in projection expert moe route; do
  "${offline[@]}" --entrypoint /opt/rad1/ggml llama-s1:v86-local "$graph" --self-test
done
```

`serve-history` opts into the 0628 parser for nine text profiles.
The aligned Mistral experiment remains separate. `moe` exercises ten
preselected Mistral experts. `route` also tests routing. Neither probe
serves a model. Keep the licenses, notices and import records in
`/opt/rad1/licenses` with redistributed copies.

# Build and verify v85

Use the [v85 release checkout](https://github.com/vahpetr/llama.cpp-s1-fork/tree/s1-public-b11498-c8bd4e0)
to reproduce the older GGML operation table and build.

The [v85 Dockerfile](flash-next-v85.Dockerfile) starts from the published
[Linux amd64 v84-long-r1 image](../../docs/s1/RELEASE-NOTES.md#v84-long-r1)
by digest. It keeps the GGUF and media runtimes together with their
matching libraries. The [new text and GGML programs](../rad1/README.md)
build from this checkout in separate directories. The image adds one
tree under `/opt/rad1`. Its default entry point remains `/app/llama-server`.

## Full local build

Use a clean checkout and a private build directory on a Zen 5 Linux
amd64 machine. The GGML build uses `GGML_NATIVE=ON`. The release build
used GCC 13.3.0, GNU binutils 2.42, Python 3.12.3, CMake 4.4.4,
Ninja 1.13.2, ROCm 7.13.0 (SDK packages `7.13.0a20260501`, gfx1151)
and [AMD clang 23.0.0git](../radiance/hy41-gfx1151/README.md#build-and-test-on-cpu).
Install Python 3.11 or newer, Git, GNU patch, GNU coreutils, Docker
BuildKit and the complete
SDK with headers, HIP compiler and gfx1151 math libraries. See the
[engine requirements](../../vendor/radiance/IMPORT.md#build-from-the-fork-root)
and [plugin build](../../vendor/radiance-models/README.md#build-and-verify).
No model, active GPU or external Radiance checkout is needed to compile.
Docker needs access to the pinned base image.

Run the following Bash commands at the checkout root. Use a fresh
directory and paths without spaces. Keep models, slots and credentials
outside the Docker build context.

```bash
set -euo pipefail
export ROCM_PATH=/absolute/path/to/rocm
export CMAKE_BUILD_PARALLEL_LEVEL=4
work=$(mktemp -d)
recipe=deploy/image
bash tools/rad1-direct/build-models.sh --verify
for stage in base relink ggml; do
  bash "$recipe/build-s1-v85.sh" "$stage" "$PWD" "$ROCM_PATH" "$work"
done
for dir in base fast aligned; do
  (cd "$work/$dir" && sha256sum --strict -c runtime.sha256)
done
python3 -IB "$recipe/package-s1-v85.py" stage --fork "$PWD" \
  --work "$work" --sdk "$ROCM_PATH" --context "$work/context"
(cd "$work/context/rad1" && sha256sum --strict --quiet -c runtime.sha256)
docker build --platform linux/amd64 --network=none -f "$recipe/flash-next-v85.Dockerfile" \
  -t llama-s1:v85-local "$work/context"
export LLAMA_S1_IMAGE=llama-s1:v85-local
export LLAMA_S1_LONG_IMAGE="$LLAMA_S1_IMAGE"
deploy/s1/test-setup.sh
deploy/s1/setup-brain.sh --dry-run
```

[Packaging](package-s1-v85.py) reads trusted local build products only.
For an exact comparison with the [release file hashes](runtime-v85.json),
append `--check-release` to the staging command in a fresh directory.
This additional check compares seven source files and the entire
314-file payload, including the runtime checksum file. A local rebuild
can differ even when the code is unchanged.

The [build script](build-s1-v85.sh) prepares the `--targets` driver
and architecture plugins. [Relinking](../../tools/rad1-direct/build-id-prompt-server.py)
applies 0624 to private copies of the archives. The second relink adds
`--aligned` for the experimental 0625 core and Mistral plugin. Keep the
two pairs separate. The GGML build compiles both CPU and HIP targets and
runs the two CPU tests. All release binaries and installed libraries use
their own search paths. The GGML operation table now has 107 entries.
Keep that whole library set separate from `/app` and older RPC peers.

## Local checks

With `LLAMA_S1_IMAGE` set as above, verify the binaries without exposing
KFD, the render node or any network. These checks use synthetic data.
For real checkpoints see the [profile and GGML guide](../rad1/README.md).

```bash
offline=(docker run --rm --network none --read-only --user 65532:65532
  --tmpfs /tmp:rw,noexec,nosuid,nodev,size=128m,mode=1777)
"${offline[@]}" --entrypoint /opt/rad1/direct "$LLAMA_S1_IMAGE" --self-test
"${offline[@]}" --entrypoint /opt/rad1/ggml "$LLAMA_S1_IMAGE" projection --self-test
"${offline[@]}" --entrypoint /opt/rad1/ggml "$LLAMA_S1_IMAGE" expert --self-test
```

The [published digests](../../docs/s1/RELEASE-NOTES.md#v85) identify the
distribution. A local build can differ because of the toolchain, CPU,
revision metadata and image history. Keep the licenses, notices and
import records from `/opt/rad1/licenses` with redistributed copies.
See [Radiance provenance](../../vendor/radiance/IMPORT.md) and the
[additional license terms](../../README.md#upstream-and-license).

## Smaller builds

The [Vulkan Dockerfile](../../.devops/vulkan.Dockerfile) still defaults to
its generic `server` target. `s1-server` builds the current standalone
[GGUF server](../README.md#the-image). For the legacy Radiance gateway
alone use `s1-v85-gateway`. This compiles the original gateway from the
checkout and preserves its tested base, image libraries and YAML allowlist.
These smaller builds omit the new `/opt/rad1` programs.

```bash
git archive HEAD | docker build --platform linux/amd64 --target s1-v85-gateway \
  -f .devops/vulkan.Dockerfile -t llama-s1:gateway-local -
LLAMA_S1_LONG_IMAGE=llama-s1:gateway-local deploy/s1/setup-brain.sh --dry-run
```

## Historical v84 builds

Use the [matching checkout](https://github.com/vahpetr/llama.cpp-s1-fork/tree/s1-public-b11483-01948d4)
for the older partial library refresh.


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
