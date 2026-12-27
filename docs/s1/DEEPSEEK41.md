# DeepSeek V4.1 Flash on the S1 fork

The experimental `s1-deepseek41` branch starts from [upstream a08d6ab72](https://github.com/ggml-org/llama.cpp/commit/a08d6ab729313aececdd998b2c803edce9600b87), which supplies the [DeepSeek V4.1 model](../../src/models/deepseek41.cpp).
Use [`s1-public`](https://github.com/vahpetr/llama.cpp-s1-fork/tree/s1-public) for v80.
This guide covers synthetic checks and a [short 1214 repeatability test](#1214-repeatability-test) on one Linux RADV system.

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
    -DCMAKE_C_FLAGS_RELEASE='-O1 -DNDEBUG' -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG' \
    -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BACKEND_DL=OFF -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-vulkan -j1 --target llama-server
build-vulkan/bin/llama-server --list-devices
```

## Masked Vulkan attention

On a Radeon 8060S with RADV and `KHR_coopmat`, changing masked values from +0 to −0 affected **477 of 32768** outputs
for one query with nine visible KV rows out of 256. The maximum absolute difference was `3.34352e-4`.
The default path reproduced the same result on `1f207dd81` and `beb887b03`, both with shared K/V and with only V changed.
With the 0578 switch enabled, the count fell to **zero**. The one-query output matched the older
`GGML_VK_DISABLE_COOPMAT=1` control bit for bit. The eight-query output stayed identical to the default.

`GGML_VK_S1_FA_SCALAR=1` selects scalar Flash Attention on RADV device `1002:1586` with cooperative matrix version 1
support for attention and no version 2 support.
It requires one query per stream, 64 query heads sharing one KV head, native F16 keys and values of width 512,
F32 queries, the `f32acc` pipeline flag, an F16 mask and no KV row list or indexed bias.
The flag does not guarantee F32 accumulation throughout the operation. For these F16 inputs the
[shader](../../ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl) uses `O_TYPE = FLOAT_TYPE` for the product of attention probabilities and V.
KV lengths, stream count, sinks and shared K/V storage are unrestricted. A direct eight-query operation keeps its original path.
A gathered batch can still match if it presents one query per stream. Other matrix operations keep their usual settings.

Use the Vulkan build above. Check that `Vulkan0` is the intended RADV device with FP16 and `KHR_coopmat`.
The [manual test](../../tests/test-s1-fa-mask.cpp) needs no model. Run each comparison in a fresh process.

```bash
cmake -S . -B build-vulkan -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build-vulkan -j1 --target test-s1-fa-mask
unset GGML_VK_DISABLE_F16 GGML_VK_DISABLE_COOPMAT GGML_VK_S1_FA_SCALAR
build-vulkan/bin/test-s1-fa-mask CPU
GGML_VK_PIPELINE_STATS=flash_attn GGML_VK_S1_FA_SCALAR=1 build-vulkan/bin/test-s1-fa-mask Vulkan0
```

Require `PASS` with `cases=4 checks=20` for the CPU and targeted runs. The test checks 16 changes to masked rows
and four changes to a visible row. Only the visible changes should affect the output.

Run `GGML_VK_PIPELINE_STATS=flash_attn build-vulkan/bin/test-s1-fa-mask Vulkan0` for the default comparison.
On the affected configuration expect exit 1 and `changed=477` on both `queries=1` lines with `tail=8000`.
The targeted run should show `changed=0`. Counts can depend on the driver and hardware.
The numerical comparison above used a separate probe with the same inputs. The public test passed all 20 checks on CPU
and on the targeted Radeon path. Pipeline statistics show compiled variants. A pass alone does not establish which kernel ran.

## Linux Vulkan direct reads

On one Linux RADV system, four synthetic `O_DIRECT` reads into `Vulkan_Host` returned `EFAULT`.
The same file descriptor and ranges worked with aligned CPU memory. Buffered reads into the Vulkan allocation also matched the reference bytes.

For fixed Vulkan banks, request direct reads with `LLAMA_MOE_CACHE_DIRECT_IO=1` and set `LLAMA_MOE_CACHE_DIRECT_HOST=1` to stage them in CPU memory.
Leave the second setting unset for the original backend buffer. Compare the same synthetic inputs with both settings.
Require the `cpu=` stage marker, a positive final direct I/O total and no read failure or mmap fallback for the CPU staging run.
Successful generation alone can hide a fallback. Check `pread` errors for the recorded errno.

The CPU ring uses 32 slots of 2 MiB each plus alignment padding. Vulkan may copy each piece into another staging buffer and synchronize the upload.
The eviction timer covers direct reads only. Measure total elapsed time separately before drawing any performance conclusion.

On `1f207dd81`, a six-layer synthetic RADV replay with CPU staging read 41,793,024 bytes in each of `off` and `shadow`.
Both runs produced identical routes, token IDs and logits. The real-model test below used only `off`.

## Before using real weights

- Verify the GGUF revision, checksums of every shard and the `deepseek41` architecture. Check the Vulkan device and driver. Synthetic checks cannot establish full-model correctness, memory fit or device performance.
- Budget host and device memory for weights, KV cache, compute buffers, staging and the operating system. On shared-memory systems, count shared capacity once. Set a memory ceiling and stop on pressure, device errors or a stall. Start with one slot, a short context and a small batch.
- Keep both tracing variables unset for real requests. Run `unset LLAMA_MOE_CACHE_TRACE LLAMA_MOE_CACHE_COST_TRACE` before starting the [server](../../tools/server/README.md). Keep synthetic traces in fresh private paths with file mode 0600.
- Start with `--moe-cache-mib 0`, `LLAMA_MOE_CACHE_BANK_BYTES=0` and `LLAMA_MOE_CACHE_COST=off`. For 0566, reserve a positive cache budget in MiB for CPU-resident experts (`--cpu-moe`) and cap each bank tensor in decimal bytes. The device must report a tensor limit.
- Compare `off` and `shadow` on identical inputs with fixed banks, `--moe-cache-cpu-share 0`, `LLAMA_MOE_CACHE_IN_GRAPH=0` and a single eligible direct reader. 0567 evaluates one eviction and 0569 extends the choice to eight misses on a single token. Only `active` changes the eviction choice.
- `LLAMA_MOE_CACHE_DIRECT_IO=1` requests direct reads. The reader can fall back to mmap at startup or after a read failure. Check the final direct I/O total in MiB and reject comparisons with missing reads, a fallback or a `MoE cost policy disabled` warning in shadow mode.
- Compare token IDs and logits against a trusted reference before increasing context or trying `active`. See the [patch list](PATCHES.md) and [settings](KNOBS.md) for scope and controls.

## 1214 repeatability test

This short test used `beb887b03`, one Radeon 8060S with RADV, and eight Q3_K_M shards of a 1214 Flash GGUF.
The steps below reproduce the comparison method. The Q3_K_M label alone cannot identify the weights.
An exact comparison requires the same verified public GGUF revision and shard checksums, build and driver.
Timings depend on the machine and cache state.
The 16 GiB setting limits the expert cache only. Check the [memory and trace precautions](#before-using-real-weights)
before trying this configuration. Set `PRIVATE_DIR` to a fresh private directory for the Unix socket,
`MODEL` to the verified first shard and `RADV_ICD` to the local driver manifest. Confirm the device index.
The test used one server process and a clean environment with these settings.

```bash
(
    set -eu
    umask 077
    unset LLAMA_MOE_CACHE_TRACE LLAMA_MOE_CACHE_COST_TRACE
    unset LLAMA_MOE_CACHE_PREAD_FD LLAMA_MOE_CACHE_PREAD_VERSION LLAMA_MOE_CACHE_UMA_UPLOAD
    unset GGML_VK_DISABLE_F16 GGML_VK_DISABLE_COOPMAT GGML_VK_PIPELINE_STATS
    export VK_DRIVER_FILES="${RADV_ICD:?}"
    export GGML_VK_VISIBLE_DEVICES=0 GGML_VK_S1_FA_SCALAR=1 LLAMA_DSV41_SPARSE=1 OMP_NUM_THREADS=4
    export GGML_VK_SUBALLOCATION_BLOCK_SIZE=4293918720 LLAMA_MOE_CACHE_BANK_BYTES=4293918720
    export LLAMA_MOE_CACHE_IN_GRAPH=0 LLAMA_MOE_CACHE_WARMUP=0 LLAMA_MOE_CACHE_COST=off
    export LLAMA_MOE_CACHE_DIRECT_IO=1 LLAMA_MOE_CACHE_DIRECT_HOST=1
    build-vulkan/bin/llama-server --model "${MODEL:?}" --host "${PRIVATE_DIR:?}/trial.sock" \
        --parallel 1 --ctx-size 4096 --batch-size 32 --ubatch-size 32 --threads 4 --threads-batch 4 \
        --threads-http 2 --temp 0 --seed 19 --no-warmup --no-context-shift --no-cache-prompt \
        --cache-ram 0 --ctx-checkpoints 0 --no-slots --no-webui --offline --metrics --fit off \
        --load-mode mmap --lazy-mode on --no-repack --device Vulkan0 --tensor-split 1 --gpu-layers all \
        --cpu-moe --moe-cache-mib 16384 --moe-cache-cpu-share 0 --flash-attn on \
        --log-verbosity 4 --log-colors off --no-log-timestamps --no-log-prefix
)
```

Send two sequential [`/completion`](../../tools/server/README.md) requests with the same synthetic token IDs
`prompt=[1,2,3,4,5,6,7,8]`.
Use `temperature=0`, `seed=19`, `n_predict=9`, `ignore_eos=true`, `cache_prompt=false`, `stream=false`,
`return_tokens=true`, `n_probs=1` and `post_sampling_probs=false`. Require zero cached prompt tokens and nine complete records.
End the server cleanly and check the direct I/O counters. These measurements came from one pair.

| Request | Server time to first token | Prompt tokens/s | Decode tokens/s | Wall time | Process reads |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 3.522 s | 2.27 | 3.36 | 5.904 s | 22.78 GiB |
| Repeat | 2.056 s | 3.89 | 5.14 | 3.617 s | 17.57 GiB |

The server counted eight decode steps after selecting the first token. The expert cache remained warm between requests.
Across the process lifetime there were 3,397 hits and 2,921 misses with 45,697.68 MiB of direct reads.
These aggregate counters include startup. The pair cannot isolate a speed effect of either switch.

All nine chosen IDs, top IDs and corresponding F32 log probabilities matched bit for bit between the two requests.
An earlier default run on `1f207dd81` changed log probabilities at eight of nine positions on repeat.
IDs also agreed across modes, but the new log probabilities differed from the first default and global-disable
controls by up to 0.14649 and 0.35243 respectively. This checks repeatability on one input.
Full-logit accuracy, quality, long contexts and individual kernel dispatches in the server remain unverified.

## Mapped uploads on 1214

On `2377da9bf` we repeated the [eight-token test](#1214-repeatability-test) on the same Radeon 8060S
and verified Q3_K_M shards. Both processes used the 16 GiB expert cache, CPU staging,
`GGML_VK_S1_FA_SCALAR=1` and `LLAMA_MOE_CACHE_COST=off`. Each process served the same request twice.
A used the original upload path. C added only [`LLAMA_MOE_CACHE_UMA_UPLOAD=1`](KNOBS.md#mapped-bank-uploads).
For this comparison a controller supplied a fresh private descriptor to each server and set
`LLAMA_MOE_CACHE_PREAD_VERSION=2` in both. The standalone command above leaves these options unset.

| Upload | Request | Server time to first token | Decode tokens/s | Wall time |
| --- | --- | ---: | ---: | ---: |
| A | First | 3.507 s | 3.37 | 5.887 s |
| A | Repeat | 2.057 s | 5.13 | 3.619 s |
| C | First | 3.552 s | 3.40 | 5.907 s |
| C | Repeat | 2.069 s | 5.23 | 3.602 s |

All four responses matched the `beb887b03` control bit for bit on the nine chosen IDs, top IDs and their
F32 log probabilities. Both processes recorded 3,397 hits and 2,921 misses including startup.
C wrote 47,917,486,080 useful bytes in 26,081 pieces directly to six mapped banks with Vulkan memory
flags `0x7` and `rejected_batches=0`. Both processes still read into CPU memory first.

Each process requested 47,921,806,848 aligned bytes and received 47,921,806,080.
Once per request, a read asked for 875,008 bytes with 874,624 bytes left in the file.
The [version 2 check](KNOBS.md#version-2-file-boundaries) matched the file and range to the verified
shard layout and confirmed the exact remaining count. Only the final 384 bytes of alignment padding
lay past EOF. Every short read requires a verified file boundary and the exact precomputed remaining count.

The two requests together took 9.506 s with A and 9.509 s with C. C decoded faster but took longer
to reach the first token. We tested one input in one order, A then C, with different GPU power management
states. The comparison cannot establish a speed advantage or accuracy on other inputs. Mapped uploads stay opt-in.
