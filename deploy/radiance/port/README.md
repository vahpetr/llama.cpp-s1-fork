# DeepSeek V4.1 Flash 1214 on gfx1151

The [DeepSeek profile](../docker-compose.deepseek-v4.1-flash-1214-radiance-uncensored.yml)
needs **two extra local files**. Build these separately from a clean checkout
of [Radiance](https://git.stilldeadco.de/radiance/radiance-ro) revision
`9de96b5faed138c869a36611e8f269d229454c4c` (2.14.0, ABI 54).

* [gfx1151.patch](gfx1151.patch) adds the `libgg1151.so` HIP plug-in
  and tests. The selected WMMA path covers 19 combinations of operation,
  dimensions and weight type. Other supported shapes use the reference
  dispatch in the plug-in. Finite tests cannot establish exact output
  equivalence for all inputs.
* [first-pass.patch](first-pass.patch) changes how the server stages
  routed expert pages in the first prompt pass. The shortcut requires
  a single rank and sequence, a 40-layer DS41 with 384 experts, top six,
  an 8,192-token slot, a 128-token batch limit and no speculation.
  The implementation checks the actual route table before skipping reads.
  Its CPU tests are part of the patch. FFmpeg stays enabled.

On the test machine a synthetic 21-token cold request took about 41.1 s
to first token on the control build and 3.9 s with first-pass routing.
Median reads fell from 86.9 GB to 8.7 GB. The next request took about
9.9 s on both. These are two samples per build in A/B/B/A order, with
identical weights and plug-in. The model still needs 284,954,742,784
bytes on disk. Keep room for Docker layers, build outputs and each
application's own files.

## Build from source

Use Linux amd64, GCC with C++20, Git, Python 3, pkg-config, Make, GNU
binutils, bubblewrap with user namespaces, Docker, an installed ROCm
SDK with `libamdhip64.so.7` and HSA, CMake and Ninja. Test toolchain
versions were GCC 13.3.0, AMD clang 23.0.0git, CMake 4.4.4 and Ninja
1.13.2. The commands below run from the root of llama.cpp. They do
not require a model or a GPU. Use a path without spaces and a local
temporary filesystem allowing execution.

```bash
set -euo pipefail
port="$PWD/deploy/radiance/port"
checkout="$(mktemp -d)/radiance"
git clone https://git.stilldeadco.de/radiance/radiance-ro.git "$checkout"
git -C "$checkout" checkout --detach 9de96b5faed138c869a36611e8f269d229454c4c
"$port/build-plugin.sh" "$checkout" --host-only
"$port/build-plugin.sh" "$checkout" "$ROCM_PATH"

docker pull --platform linux/amd64 docker.io/vahpetr/llama-cpp-s1-fork@sha256:4dd83ddc445760a086a93d9121d731dac4954f2515729ed2631d670606673c4c
work="$(mktemp -d /tmp/s1-ds41-ffmpeg.XXXXXXXX)"
curl -fLSs https://ffmpeg.org/releases/ffmpeg-8.1.3.tar.xz -o "$work/ffmpeg-8.1.3.tar.xz"
"$port/sdk.sh" "$work"
"$port/build-server.sh" "$checkout" "$ROCM_PATH" \
  "$(dirname "$(command -v cmake)")" "$(dirname "$(command -v ninja)")" "$work/sdk"
```

`sdk.sh` checks the source archive, prepares the FFmpeg headers and
matches them to the shared libraries from the published v84 amd64 image.
The server build uses those libraries for linking. The CPU test in
`build-plugin.sh` validates the reference formats and dispatch rules.
`device-test` is a separate executable and is never run by the build.

Each build prints its own `output=` directory. Keep the two directories
from the full builds. Verify and install the two files into a fresh
user-owned directory. Substitute those paths before running this example.

```bash
plugin_build=/tmp/s1-ds41-hip.XXXXXXXX
engine_build=/tmp/s1-ds41-rad.XXXXXXXX
(cd "$plugin_build" && sha256sum --check runtime.sha256)
(cd "$engine_build" && sha256sum --check runtime.sha256)
runtime=$(mktemp -d "$HOME/s1-ds41.XXXXXXXX")
install -m 0644 "$plugin_build/libgg1151.so" "$runtime/"
install -m 0755 "$engine_build/radiance-ds41" "$runtime/"
export DS41_PLUGIN="$runtime/libgg1151.so"
export DS41_ENGINE="$runtime/radiance-ds41"
sha256sum "$DS41_PLUGIN" "$DS41_ENGINE"
```

Then follow the [Compose instructions](../README.md#run-locally)
with the DeepSeek model, Compose file and `deepseek41` API ID. Both
artifacts are mounted read-only and affect only that container.
The tested binaries had these SHA-256 values. Local compiler or SDK
changes can alter them.

```text
02b3ed5093032fbaac671928ea70d128fbdcb7a7b7615f950a9267b861b2bc5e  libgg1151.so
2a972251fb389adab961434ba4ff3790d32f0a7c7a24e0aa8cd356c3e33d9b03  radiance-ds41
```

## Attribution

The Radiance changes here are distributed under [Apache-2.0](LICENSE).
Keep the original [NOTICE](NOTICE) and [ggml MIT notice](LICENSE.ggml).
The upstream [FFmpeg release](https://ffmpeg.org/releases/) supplies
the development headers. The image retains its own runtime notices.
No model weights, ROCm libraries or FFmpeg binaries are included here.
