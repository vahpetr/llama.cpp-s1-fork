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
    "$bin/test-llama-archs" -a deepseek41 -s 1 -o six --dsv41-engram
    "$bin/test-llama-archs" -a deepseek41 -s 1 -o seven --dsv41-skipped-rows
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
    grep -Fxq 'skipped_rows  SKIP  use --dsv41-skipped-rows for top-k reuse after the last KV source' six-skipped_rows.log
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

## Vulkan option names

Use the new names with a Vulkan library built from patch 0596 or later. Set each option in a fresh process.
Keep the old names with earlier libraries. Those libraries ignore the new names.

| Older spelling | Current spelling | Accepted values |
| --- | --- | --- |
| `GGML_VK_S1_FA_SCALAR` | `GGML_VK_FA_FORCE_SCALAR` | Unset or `0` for the default, `1` for the targeted path below |
| `GGML_VK_S1_STRICT_GTT` | `GGML_VK_STRICT_UMA_HEAP_SPLIT` | Unset for the default, `1` for the [placement diagnostic](KNOBS.md#vulkan-buffer-placement-on-radv) |

Both old names still work. If both spellings of an option are set, their values must be identical.
The backend exits with status 3 on first use for conflicting values or invalid new values, including an empty string.
With only the old attention spelling set, any value other than `1` still leaves the default in place.
The old placement spelling still selects the `s1_gtt` journal prefix. The new spelling alone selects `vk_uma_heap_split`.
The hardware and tensor checks are unchanged. The measured configurations below retain the original names.

## Masked Vulkan attention

On a Radeon 8060S with RADV and `KHR_coopmat`, changing masked values from +0 to −0 affected **477 of 32768** outputs
for one query with nine visible KV rows out of 256. The maximum absolute difference was `3.34352e-4`.
The default path reproduced the same result on `1f207dd81` and `beb887b03`, both with shared K/V and with only V changed.
With the 0578 switch enabled, the count fell to **zero**. The one-query output matched the older
`GGML_VK_DISABLE_COOPMAT=1` control bit for bit. The eight-query output stayed identical to the default.

`GGML_VK_FA_FORCE_SCALAR=1` selects scalar Flash Attention on RADV device `1002:1586` with cooperative matrix version 1
support for attention and no version 2 support.
It requires one query per stream, 64 query heads sharing one KV head, native F16 keys and values of width 512,
F32 queries, the `f32acc` pipeline flag, an F16 mask and no KV row list or indexed bias.
The flag does not guarantee F32 accumulation throughout the operation. For these F16 inputs the
[shader](../../ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.glsl) uses `O_TYPE = FLOAT_TYPE` for the product of attention probabilities and V.
KV lengths, stream count, sinks and shared K/V storage are unrestricted. A direct eight-query operation keeps its original path.
A gathered batch can still match if it presents one query per stream. Other matrix operations keep their usual settings.

Use the Vulkan build above. Check that `Vulkan0` is the intended RADV device with FP16 and `KHR_coopmat`.
The [manual test](../../tests/test-vk-fa-mask.cpp) needs no model. The earlier target `test-s1-fa-mask` uses the same source.
Run each comparison in a fresh process.

```bash
cmake -S . -B build-vulkan -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=ON
cmake --build build-vulkan -j1 --target test-vk-fa-mask
unset GGML_VK_DISABLE_F16 GGML_VK_DISABLE_COOPMAT GGML_VK_S1_FA_SCALAR GGML_VK_FA_FORCE_SCALAR
unset GGML_VK_S1_STRICT_GTT GGML_VK_STRICT_UMA_HEAP_SPLIT
build-vulkan/bin/test-vk-fa-mask CPU
GGML_VK_PIPELINE_STATS=flash_attn GGML_VK_FA_FORCE_SCALAR=1 build-vulkan/bin/test-vk-fa-mask Vulkan0
```

Require `PASS` with `cases=4 checks=20` for the CPU and targeted runs. The test checks 16 changes to masked rows
and four changes to a visible row. Only the visible changes should affect the output.

Run `GGML_VK_PIPELINE_STATS=flash_attn build-vulkan/bin/test-vk-fa-mask Vulkan0` for the default comparison.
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
    unset LLAMA_MOE_CACHE_DRAIN_FD GGML_VK_S1_STRICT_GTT GGML_VK_STRICT_UMA_HEAP_SPLIT
    unset GGML_VK_S1_FA_SCALAR
    unset GGML_VK_DISABLE_F16 GGML_VK_DISABLE_COOPMAT GGML_VK_PIPELINE_STATS
    export VK_DRIVER_FILES="${RADV_ICD:?}"
    export GGML_VK_VISIBLE_DEVICES=0 GGML_VK_FA_FORCE_SCALAR=1 LLAMA_DSV41_SPARSE=1 OMP_NUM_THREADS=4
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

## Vulkan placement on 1214

### Running without an external controller

The [standalone example](#1214-repeatability-test) uses the ordinary Vulkan allocator.
Keep `LLAMA_MOE_CACHE_PREAD_FD`, `LLAMA_MOE_CACHE_PREAD_VERSION` and `LLAMA_MOE_CACHE_DRAIN_FD` unset.
This disables the read journal and controlled pauses. To check placement alone on a compatible system,
follow the [device requirements and exit rules](KNOBS.md#vulkan-buffer-placement-on-radv) and add
`export GGML_VK_STRICT_UMA_HEAP_SPLIT=1` inside that subshell immediately before starting the server.
The controller's inherited descriptors and memory safeguards are separate from this option.

### Measured configuration

We used one Radeon 8060S with RADV. The server and supporting libraries came from `e821ec2ca` (0584).
Only `libggml-vulkan.so.1` came from `7809737ed` (0584 plus 0591 and 0592).
Check the Vulkan library selected by the loader as well as the server version.
The measured SHA-256 values were `b4bde4c97437230437e6da502fd46556d1d47a31dc34ce897b18beb4258d6ba7`
for `llama-server` and `12ecbbb4c39c6aaefab2b749b0914e9d4da337e3516f7992727c308de6dd67f8`
for the Vulkan library. Different toolchains can produce different binaries.

For each context size we started a fresh process with a 64 GiB expert cache.
The first five runs used a 12 GiB container memory limit. For the 1,048,576-position run we used 10 GiB
and required the complete first shard in the page cache at five checks through the load barrier.
A separate CPU-only process verified its SHA-256 beforehand. These checks cannot guarantee later residency.
The controller enforced additional host and device memory reserves and a 25 ms limit for each [pause](DRAIN.md).
The six context settings tested **allocation**. Each request evaluated 128 synthetic prompt IDs (1 through 128)
and eight subsequent decode positions, generating nine tokens. We sent the same request twice per process,
using the [repeatability settings](#1214-repeatability-test) with no prompt reuse.
In every response, the nine chosen IDs, top IDs and corresponding F32 log probabilities matched the
4,096-position control on 0584. Packing these four fields in order as little-endian `<ifif`
for all nine rows gave SHA-256 `ea23c5176ee1463648276094212c672f99202cc6e658bb3c6023823db9eb5d8c`.
This covers one input and does not establish accuracy on long prompts.

The 21 expert bank allocations and two large weight buffers requested 77,180,960,768 bytes on heap 1.
That left 486,367,232 bytes of its advertised capacity. The 16 smaller buffers used type 5 on heap 0.
At 1,048,576 positions, KV buffers requested 3,365,957,632 bytes and compute used about 297.75 MiB.
These numbers describe Vulkan requests. Physical residency and pressure can change independently.

### Checking the recorded launch

For an offline check, start with the argument list in the standalone example, including the executable.
Preserve its order and substitute the following values from the isolated container.

| Argument | Recorded value |
| --- | --- |
| Executable | `/trial/llama-server` |
| `--model` | `/models/DeepSeek-V4.1-Flash-1214-Uncensored-Q3_K_M-00001-of-00008.gguf` |
| `--host` | `/ipc/test.sock` |
| `--ctx-size` | One decimal value from the table below |
| `--moe-cache-mib` | `65536` |

Hash the 60 UTF-8 argument strings in order, appending one NUL byte to each, including the last.

| Context size | SHA-256 of argv |
| --- | --- |
| 32768 | `3e937171baedd6b27aad32a46539a6141abe100bdd996f1cf4f040cdaa652415` |
| 65536 | `983aab3a7e62652de20ff5fe1b594af4062817ad1d6aef7079d981aaf404a4f4` |
| 131072 | `c66b69e81cd53b3ba94f0e2778dd21f61e1fb5c69d50447190b45016368f7672` |
| 262144 | `c5aa6e5f56debe87ca906af367f9e315738b80c883f13cbe8f060d27711aa479` |
| 524288 | `98d0488527160b87c8dc9ccf4886ffcda46aac227e3187d55e4772408fd17b31` |
| 1048576 | `a5cace3b0314386758520918c2bdf0bd61009f16b3a5c1cbad71fa2d571f82ea` |

The recorded environment had exactly 22 entries. Use the twelve exports in the standalone example,
including `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json`, and the following ten entries.
Descriptors 32 and 33 identify the controller's actual [version 2 mapping](KNOBS.md#version-2-file-boundaries)
and [connected socket](DRAIN.md). Assigning these numbers in a shell cannot create either resource.

```text
PATH=/usr/bin:/bin
LC_ALL=C
HOME=/tmp
TMPDIR=/tmp
MESA_SHADER_CACHE_DIR=/tmp
LD_LIBRARY_PATH=/trial
GGML_VK_S1_STRICT_GTT=1
LLAMA_MOE_CACHE_PREAD_FD=32
LLAMA_MOE_CACHE_PREAD_VERSION=2
LLAMA_MOE_CACHE_DRAIN_FD=33
```

Append NUL to each UTF-8 `name=value` entry, sort the resulting byte strings and concatenate them.
The environment SHA-256 was `f39f36116d964c84335fd6c4936991727b0ab7a8a4416a04f861e3e6d163508e`.
