# Running DeepSeek V4.1 from the v81 image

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
