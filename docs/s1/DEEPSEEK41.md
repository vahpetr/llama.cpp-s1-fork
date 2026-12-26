# DeepSeek V4.1 Flash on the S1 fork

The experimental `s1-deepseek41` branch starts from [upstream a08d6ab72](https://github.com/ggml-org/llama.cpp/commit/a08d6ab729313aececdd998b2c803edce9600b87), which supplies the [DeepSeek V4.1 model](../../src/models/deepseek41.cpp).
Use [`s1-public`](https://github.com/vahpetr/llama.cpp-s1-fork/tree/s1-public) for v80.
This guide covers synthetic checks and the prerequisites for a separate full-model evaluation.

## Linux CPU checks

Use a fresh checkout, Bash, Git, CMake 3.22.1 or newer, Make, a C compiler, a C++17 compiler and Python 3.10 or newer.
The four targets below use synthetic data and require no downloaded weights.

```bash
git clone --branch s1-deepseek41 --single-branch https://github.com/vahpetr/llama.cpp-s1-fork.git
cd llama.cpp-s1-fork
cmake -S . -B build -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS_RELEASE='-O1 -DNDEBUG' -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG' \
    -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BACKEND_DL=OFF -DGGML_CCACHE=OFF \
    -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_SYCL=OFF -DGGML_OPENCL=OFF \
    -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=ON -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_MTMD=OFF \
    -DLLAMA_SUBPROCESS=OFF -DLLAMA_OPENSSL=OFF
cmake --build build -j1 --target test-moe-cost test-moe-banks test-llama-archs test-llama-context
```

Run the next block from the repository root. The temporary directory separates three exports that share the same filename.
The default fixture and the wider Engram fixture from 0565 both have six layers.
Only the seven-layer export exercises top-k reuse after the last KV source.

```bash
(
    set -euo pipefail
    umask 077
    unset LLAMA_MOE_CACHE_TRACE LLAMA_MOE_CACHE_COST_TRACE
    export OMP_NUM_THREADS=1 TEST_ARG_HARDWARE_CONCURRENCY=1
    export LLAMA_DSV41_SPARSE=1 GGML_SCHED_DEBUG_REALLOC=1
    python3 -IB -m unittest discover -s tests/s1 -p 'test_moe_*trace.py'
    bin="$PWD/build/bin"
    work=$(mktemp -d)
    printf 'Synthetic fixtures and logs in %s\n' "$work"
    cd "$work"
    "$bin/test-moe-banks"
    "$bin/test-moe-cost"
    strip_test_colors() {
        sed -E 's/\x1b\[[0-9;]*m//g'
    }
    "$bin/test-llama-archs" -a deepseek41 -b CPU -s 1 2>&1 | strip_test_colors | tee arch.log
    grep -Fxq 'Summary: all 1 test(s) passed' arch.log
    awk -F'|' '
        $2 ~ /^ *deepseek41$/ && $3 ~ /(^ *CPU|\(CPU\))$/ && $4 ~ /^ *MoE$/ &&
        $5 ~ /^ *OK +\([0-9.]+e[+-][0-9]+\)$/ && $6 ~ /^ *OK$/ { passed++ }
        END { exit passed != 1 }
    ' arch.log
    mkdir native six seven
    "$bin/test-llama-archs" -a deepseek41 -s 1 -o native
    "$bin/test-llama-archs" -a deepseek41 -s 1 -o six --s1-engram
    "$bin/test-llama-archs" -a deepseek41 -s 1 -o seven --s1-skipped-rows
    check_context_case() {
        "$bin/test-llama-context" -m "$1/deepseek41-moe.gguf" --test "^$2$" \
            -ngl 0 -fa on -t 1 -tb 1 -s 1 --logs "$1-$2.detail" 2>&1 | strip_test_colors | tee "$1-$2.log"
        grep -Fxq 'cases    : 1' "$1-$2.log"
        grep -Fxq "passed   : $3" "$1-$2.log"
        grep -Fxq "skipped  : $4" "$1-$2.log"
        grep -Fxq 'failed   : 0' "$1-$2.log"
    }
    check_context_case native baseline 1 0
    check_context_case six baseline 1 0
    check_context_case six skipped_rows 0 1
    grep -Fxq 'skipped_rows  SKIP  use --s1-skipped-rows for top-k reuse after the last KV source' six-skipped_rows.log
    check_context_case seven skipped_rows 1 0
    grep -Fxq 'skipped_rows  OK' seven-skipped_rows.log
)
```

Require `OK` for the CPU MoE comparison and GGUF roundtrip. The mixed batch column may show `SKIP`.
**Require one pass and zero skips on seven layers.** A skipped test also exits successfully. The `seven-skipped_rows.detail` directory contains the NMSE measurements.
The six-layer skip is the negative control. For independent replay of both synthetic eviction tests, follow [Synthetic traces](KNOBS.md#synthetic-traces).

HamsterPark's [#34914](https://github.com/ggml-org/llama.cpp/pull/34914) rebuilds the attention mask when the window changes, even if the row count stays the same.
To reproduce the regression, compare the test commit `ec94d87bf` and fix `1fb0d9cb1` in separate builds using the [same seven-layer GGUF](KNOBS.md#skipped-rows).
Compare the final logits at microbatch sizes 128 and 64 for 64 tokens followed by 2, 16 or 32 more. The NMSE limit is `5e-5`.

The CPU comparison used the same synthetic GGUF on both commits (SHA-256 `39f524a1977e943626552bc12f12c07f845743f19d3cf3fe00dc593a2d51b0a3`).
On `ec94d87bf`, the fifth measurement failed with a 16-token tail and cache fill `0x3e`. The largest observed NMSE was `6.44671e-4`.
On `1fb0d9cb1`, all nine measurements passed with a maximum NMSE of `4.46693e-12`. These results cover the CPU fixture only.

## Vulkan server build

Use a separate build directory. Install the [Vulkan headers and loader](../build.md#vulkan).
CMake fetches the pinned Shaderc sources and dependencies unless you supply a populated checkout as described in the build guide.

```bash
cmake -S . -B build-vulkan -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-vulkan -j1 --target llama-server
build-vulkan/bin/llama-server --list-devices
```

## Masked Vulkan attention

On `1f207dd81`, a synthetic test on Radeon 8060S with RADV used one query and nine visible rows out of 256.
Changing only masked V values from +0 to -0 changed 477 of 32768 outputs (maximum absolute difference `3.34353e-4`).
The eight-query control, CPU and Vulkan with `GGML_VK_DISABLE_COOPMAT=1` remained invariant under the same change.
These measurements predate 0578. The targeted path still needs device and model validation.

`GGML_VK_S1_FA_SCALAR=1` selects scalar Flash Attention on RADV device `1002:1586` with cooperative matrix version 1.
It requires one query per stream, 64 query heads sharing one KV head, native F16 keys and values of width 512,
F32 queries and accumulation, an F16 mask, and no KV row list or indexed bias.
KV lengths, stream count, sinks and shared K/V storage are unrestricted. A direct eight-query operation keeps its original path.
A gathered batch can still match if it presents one query per stream. Other matrix operations keep their usual settings.

Use the Vulkan build above and confirm the intended device is `Vulkan0`. The manual test needs no model.

```bash
cmake -S . -B build-vulkan -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build-vulkan -j1 --target test-s1-fa-mask
unset GGML_VK_DISABLE_COOPMAT GGML_VK_S1_FA_SCALAR
build-vulkan/bin/test-s1-fa-mask CPU
GGML_VK_S1_FA_SCALAR=1 build-vulkan/bin/test-s1-fa-mask Vulkan0
```

For the default comparison run `build-vulkan/bin/test-s1-fa-mask Vulkan0` with both variables unset.
Require `PASS` with `cases=4 checks=20` for the CPU and targeted runs. Each run checks one and eight queries with shared and separate K/V.
All masked changes must preserve output bits. A visible change must affect the result in each case.

## Linux Vulkan direct reads

On one Linux RADV system, four synthetic `O_DIRECT` reads into `Vulkan_Host` returned `EFAULT`.
The same file descriptor and ranges worked with aligned CPU memory. Buffered reads into the Vulkan allocation also matched the reference bytes.

For fixed Vulkan banks, request direct reads with `LLAMA_MOE_CACHE_DIRECT_IO=1` and set `LLAMA_MOE_CACHE_DIRECT_HOST=1` to stage them in CPU memory.
Leave the second setting unset for the original backend buffer. Compare the same synthetic inputs with both settings.
Require the `cpu=` stage marker, a positive final direct I/O total and no read failure or mmap fallback for the CPU staging run.
Successful generation alone can hide a fallback. Check `pread` errors for the recorded errno.

The CPU ring uses 32 slots of 2 MiB each plus alignment padding. Vulkan may copy each piece into another staging buffer and synchronize the upload.
The eviction timer covers direct reads only. Measure total elapsed time separately before drawing any performance conclusion.

## Before using real weights

- Verify the GGUF revision, checksums of every shard and the `deepseek41` architecture. Check the Vulkan device and driver. Synthetic checks cannot establish full-model correctness, memory fit or device performance.
- Budget host and device memory for weights, KV cache, compute buffers, staging and the operating system. On shared-memory systems, count shared capacity once. Set a memory ceiling and stop on pressure, device errors or a stall. Start with one slot, a short context and a small batch.
- Keep both tracing variables unset for real requests. Run `unset LLAMA_MOE_CACHE_TRACE LLAMA_MOE_CACHE_COST_TRACE` before starting the [server](../../tools/server/README.md). Keep synthetic traces in fresh private paths with file mode 0600.
- Start with `--moe-cache-mib 0`, `LLAMA_MOE_CACHE_BANK_BYTES=0` and `LLAMA_MOE_CACHE_COST=off`. For 0566, reserve a positive cache budget in MiB for CPU-resident experts (`--cpu-moe`) and cap each bank tensor in decimal bytes. The device must report a tensor limit.
- Compare `off` and `shadow` on identical inputs with fixed banks, `--moe-cache-cpu-share 0`, `LLAMA_MOE_CACHE_IN_GRAPH=0` and a single eligible direct reader. 0567 evaluates one eviction and 0569 extends the choice to eight misses on a single token. Only `active` changes the eviction choice.
- `LLAMA_MOE_CACHE_DIRECT_IO=1` requests direct reads. The reader can fall back to mmap at startup or after a read failure. Check the final direct I/O total in MiB and reject comparisons with missing reads, a fallback or a `MoE cost policy disabled` warning in shadow mode.
- Compare token IDs and logits against a trusted reference before increasing context or trying `active`. See the [patch list](PATCHES.md) and [settings](KNOBS.md) for scope and controls.
