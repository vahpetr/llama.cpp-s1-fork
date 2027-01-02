# Fork flags and env knobs

Everything this fork adds on top of upstream's options: server flags first, then environment variables by area. Env knobs are
read once at start (or at context/memory creation). Upstream flags I rely on but did not add (`--ctx-checkpoints`,
`--checkpoint-min-step`, `--spec-*` except the ones below, `--kv-unified`, `--no-context-shift`) are documented upstream.

Class: **EXACT** = outputs and state bytes identical with the knob on and off (proven by a gate); **COMPOSITION** = same math per
op but a different batching / selection route, so near-ties can flip a token (classified by replay, see AGENTS.md); **LOSSY**
= changes numerics; **SCHED** = scheduling or memory only, never outputs; **DIAG** = logging / checks / test-only.
The historical tables describe v77 (fork revision `ba604efa9`, `p16f-tool-limits`). "prod" = the value in my s1 brain composes
(`deploy/s1/`, v77); "-" = unset (the default). Rows marked (?) I have not re-checked
against the code for this table.

## Unreleased CPU tests

| Command | Scope |
|---|---|
| `test-rad1 [--dump] FILE` | `[TAG_RAD1_CATALOG]` DIAG. Read-only RAD1 v2 catalog check. Omit all arguments to run the synthetic CTest. `--dump` emits TSV including template, vocabulary and small weight samples. Keep it private. |
| `test-rad1-qwen38 [--bench] [FILE]` | `[TAG_RAD1_CPU]` DIAG. Qwen3.8 Flash-Next IQR V4, layer 0 expert 0, gate/up and down. |
| `test-rad1-mistral5 [FILE]` | `[TAG_RAD1_CPU]` DIAG. Mistral 5 Nano IQ8R RTN, block 0 GDP output projection. |
| `test-rad1-flashnext [OPTIONS] FILE` | `[TAG_RAD1_BLOCKS]` DIAG. [Qwen3.8 Flash-Next IQR V4](#rad1-cpu-block-probes), up to 48 layers. |
| `test-rad1-mistral5-blocks [OPTIONS] FILE [IDS [COUNT [DEPTH]]]` | `[TAG_RAD1_BLOCKS]` DIAG. [Mistral 5 Nano IQ8R RTN](#rad1-cpu-block-probes), up to 40 blocks. |
| `test-rad1-text MODEL FILE [OPERATION]` | `[TAG_RAD1_TEXT]` DIAG. [Plain UTF-8](#rad1-plain-text) using the embedded vocabulary. Select `qwen` or `m5`. |

The probe requires ordered, non-overlapping tables, entries and planes. Tables
must precede the weight pool, with at most 64 MiB of front matter and 128 MiB
of cumulative string references. It accepts a single BPE vocabulary. Encoding
checks cover the observed plain, affine and trellis layouts (including the
required `trellis.mad` parameters), with no transform or `fwht128`. The probe
checks plane geometry and samples up to 16 bytes at each end of the nonexpert
planes in block 0 and the planes of layer 0 expert 0 (1,024 planes maximum).
It does not decode weights or change the model loader.
Compare locally with `python3 -IB tests/rad1-reference.py --check build/bin/test-rad1 FILE`.

The 0612 projection tests use the built-in GGML CPU backend (`GGML_CPU=ON`,
`GGML_BACKEND_DL=OFF`, `LLAMA_USE_SYSTEM_GGML=OFF`). Run without model
arguments for synthetic fixtures. A local file selects real matrices by name
after catalog validation (up to 32 matrices and 128 MiB of plane data).
Each test executes a custom GGML CPU node with F32 activation and result
tensors. Its callback retains the prepared weights outside the graph.
These measurements cover individual operations only. Neither test starts
a server, samples tokens or changes the GGUF path.

```bash
cmake --build build --target test-rad1 test-rad1-qwen38 test-rad1-mistral5 test-gguf
ctest --test-dir build -R '^(test-rad1(-qwen38|-mistral5)?|test-gguf)$' --output-on-failure
build/bin/test-rad1-qwen38 --bench "$QWEN_RAD"
build/bin/test-rad1-mistral5 "$MISTRAL_RAD"
```

For an optional comparison against a local Radiance 2.14.0 checkout
(`9de96b5faed138c869a36611e8f269d229454c4c`), use the following from the
fork root after a shared Linux CPU build. The Qwen reference expects AVX2
and FMA, and the Mistral reference expects AVX-512. The regular targets
are independent of that checkout.

```bash
bash tests/rad1-qwen38-upstream.sh "$RADIANCE" build "$QWEN_RAD"
bash tests/rad1-mistral5-reference.sh "$RADIANCE" build "$MISTRAL_RAD"
```

## RAD1 CPU block probes

`[TAG_RAD1_BLOCKS]` DIAG 0614 runs one text sequence on one GGML CPU
task per custom node. Scope is limited to the two Uncensored Radiance
checkpoint layouts above. The validated catalog reads weight planes or
slices on demand (128 MiB maximum per read). The tests accept token IDs
and apply no chat template. They leave the model loader, server, GPU and
GGUF path unchanged. MTP, media and long contexts are outside this test.

Run the 0612 build above first. Both new binaries run synthetic fixtures
when called without arguments. The real examples use the vocabulary pieces
for `The capital of Japan is`, including BOS only for Mistral.

```bash
cmake --build build --target test-rad1-flashnext test-rad1-mistral5-blocks test-rad1-text
ctest --test-dir build -R '^(test-rad1.*|test-gguf)$' --output-on-failure
build/bin/test-rad1-flashnext --ids 760,6511,314,6124,369 --generate 3 "$QWEN_RAD"
build/bin/test-rad1-mistral5-blocks "$MISTRAL_RAD" 1,2599,9056,1398,14756,1460 6
```

- Flash-Next uses `--layers 1..48`, `--ids i,j,...` and `--generate N`.
  A prompt chunk holds up to 64 tokens, with dense QSA only and at most
  2,050 positions. `--trace` prints diagnostics. `--check` compares with
  uncached incremental replay including GDN, KV, PLE and expert IDs, and
  checks the ten protected BF16 pairs.
- Mistral reads one token at a time. Its 72 sublayers form 40 blocks
  with 32 GDP mixers, eight SDSA mixers and 28 routed MXFP4 branches.
  Supply comma-separated IDs, prediction count and optional depth 1..40.
  The limit is 2,049 positions. The top-2,048 transition has a synthetic
  fixture. Passing the file alone uses a fixed France prompt and two
  predictions.
- Each probe counts prompt length plus predictions minus one against its
  limit. A partial stack requires one prediction and emits residual
  diagnostics only. A complete stack uses greedy decoding.

Weight caches are off by default. Insert flags before the model path.
They retain the following payloads per full session, in addition to
catalogs, activations and state. Both models support a head cache with
one trunk choice. Flash-Next can also retain all hyper-connection
mixers. Routed expert pairs remain transient.

| Model | Flag | Retained bytes | Reuse after first use |
|---|---|---:|---|
| Flash-Next | `--cache-trunk` | 1,890,389,760 | Reuse expanded U5 `ssm_inz` or `attn_qg` across chunks. |
| Flash-Next | `--cache-head` | 655,564,800 | Reuse transposed I8 and F32 scales at full depth. |
| Flash-Next | `--cache-hc` | 1,297,223,680 | Reuse 97 mixer projection pairs with E4M3 codes expanded to BF16 and F32 scales. |
| Mistral | `--cache-trunk` | 1,993,605,120 | Retain GDP input and output planes in their original I8/BF16 order. |
| Mistral | `--cache-all-trunk` | 3,380,183,040 | Retain all fixed FWHT planes including GDP. |
| Mistral | `--cache-head` | 817,889,280 | Reuse transposed I8 and BF16 scales at full depth. |

Mistral also accepts `--simd-mxfp4` on x86-64 builds with AVX-512F
support. This evaluates 16 routed rows at once and preserves the scalar
order of the 32 products per group. It retains no extra weights. The
option fails on unsupported hosts. Compare the same cache flags and
prompt with and without this switch.

TTFT excludes catalog and session setup. Mistral prepares its graphs at
setup. Flash-Next creates a graph inside each timed chunk. TTFT includes
weight reads, first-use cache preparation, the output projection and
greedy selection.
Prompt throughput excludes that projection and selection. Decode throughput
counts subsequent steps including weight reads, projection and selection.
Read counters measure logical payload bytes. Host file caching can affect
timings. Use separate runs for timing and numerical checks.

The adapters draw on `arch/qwen4exp_fp8`, `arch/mistrallarge5`, `abi`,
`libavx/avx_support.cpp` and `libref` from Radiance
`9de96b5faed138c869a36611e8f269d229454c4c`
(Copyright 2026 Deadcode and the radiance contributors, Apache-2.0).
Optional scripts compare numerical stages on the same operator inputs
with pinned local code. They do not compare complete runtime sessions.

```bash
bash tests/rad1-flashnext-ref.sh "$RADIANCE" build --layers 4 --ids 9419,0 "$QWEN_RAD"
bash tests/rad1-mistral5-block-reference.sh "$RADIANCE" build --cache-head --cache-trunk "$MISTRAL_RAD" 1 2
```

## Optional gfx1151 tests

The HIP SDK under `$ROCM_PATH` must provide `llvm/bin/clang++`, `include/hip`,
`amdgcn/bitcode` and `lib/libamdhip64.so.7`. The two build scripts print the
executable SHA-256 without opening the GPU. The pinned checkout above adds
Radiance's original `libhalo` kernels for paired timings. Passing `-` as the
second argument builds `test-rad1-mistral5-hip-native` or
`test-rad1-qwen38-hip-native` for correctness checks only. Each takes the
same single model argument as its paired counterpart.

```bash
bash tests/rad1-mistral5-hip.sh "$ROCM_PATH" "$RADIANCE" build
bash tests/rad1-qwen38-hip.sh "$ROCM_PATH" "$RADIANCE" build
```

Run the following commands only in an authorized exclusive GPU window on
an idle Linux gfx1151 wave32 host, under its GPU lock and job limits.
Use the reviewed executables and the same SDK.

```bash
LD_LIBRARY_PATH="$ROCM_PATH/lib" build/bin/test-rad1-mistral5-hip "$MISTRAL_RAD"
LD_LIBRARY_PATH="$ROCM_PATH/lib" build/bin/test-rad1-qwen38-hip "$QWEN_RAD"
```

Both Qwen executables run two gate/up paths automatically. `control`
reproduces libhalo's biased accumulation. Its `original_f32_gate=FAIL`
is diagnostic and disqualifies that path as a candidate. `direct` converts
integer dot products to FP32 without the bias. It must match the CPU wave
simulation in BF16 and stay within 0.02 relative RMS of the FP32 projection.
Both down projections must stay within 0.005. The paired build requires
BF16 parity with libhalo for control gate/up and both down projections.
It reports direct gate/up differences separately.

The probes use synthetic activations and one selected projection or expert.
Timings cover repeated launches on prepared buffers. They exclude startup,
tokenization, KV cache management and full-model inference. These tests do
not register a GGML GPU backend or establish TTFT or tokens per second.

The numerical probes adapt Radiance's `core/runtime/cputail*.cpp`,
`kernelcommon/rad_gpu_iqr.h`, `kernelcommon/rad_gpu_iqr_dec.h`,
`kernelcommon/rad_gpu_fwht_gfx11.h`,
`libquant/lq_grid.cpp`, `abi/rad_plugin.h`, `libref` routines and
`libhalo/{halo_q8.h,halo_gemm_fp8a8.hip,halo_moe_iqr.hip,halo_moe_gemv.hip}`.
Copyright 2026 Deadcode and the radiance contributors.
Retain the [Apache-2.0 license](../../deploy/radiance/port/LICENSE),
[notices](../../deploy/radiance/port/NOTICE) and [GGML attribution](../../deploy/radiance/port/LICENSE.ggml)
with redistributed adaptations. The surrounding fork retains its MIT license.

## RAD1 HIP block probes

`[TAG_RAD1_GPU]` DIAG 0615 adds standalone executables for the two
[0614 checkpoints](#rad1-cpu-block-probes). GGML CPU custom nodes dispatch
HIP kernels on one stream. These tests run one sequence of token IDs with
greedy decoding. They add no GGML GPU backend, model loader or server path.
The regular CPU build needs no ROCm SDK and gains a Flash-Next routing and
cache fixture. The HIP tests stay outside CMake and CTest.

Use the Linux SDK described [above](#optional-gfx1151-tests) and a shared
CPU build with the built-in GGML backend. The scripts need no Radiance
checkout. They compile offline, install into `build/bin` and print SHA-256
digests. Both use `c++` for C++17 host sources and the SDK compiler
`clang++ -x hip --offload-arch=gfx1151` for HIP. Both set `-O3 -ffp-contract=off`.
Flash-Next adds `-fno-fast-math -DRAD1_FLASHNEXT_HIP=1` and uses C++20
for HIP. Mistral uses `-DRAD1_M5_GPU` and C++17 for both. The 0614 CMake
targets set `-ffp-contract=off` on GNU and Clang outside MSVC mode.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_USE_SYSTEM_GGML=OFF -DGGML_CPU=ON \
    -DGGML_BACKEND_DL=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF -DGGML_CUDA=OFF
cmake --build build -j2 --target test-rad1 test-rad1-qwen38 test-rad1-mistral5 \
    test-rad1-flashnext test-rad1-mistral5-blocks test-rad1-text test-gguf
ctest --test-dir build -R '^(test-rad1.*|test-gguf)$' --output-on-failure
bash tests/rad1-flashnext-hip.sh "$ROCM_PATH" build
bash tests/rad1-mistral5-blocks-hip.sh "$ROCM_PATH" build
```

Use reviewed binaries, local model files and the same libraries for every
run. `--plan` reads the catalog and checks the requested HIP allocation
budget before device initialization. Allow extra memory for the driver,
host buffers, page cache and CPU comparisons.

```bash
libs="$PWD/build/bin:$ROCM_PATH/lib"
qwen=build/bin/test-rad1-flashnext-hip
mistral=build/bin/test-rad1-mistral5-blocks-hip
qwen_args=(--ids 760,6511,314,6124,369 --generate 3 "$QWEN_RAD")
mistral_args=("$MISTRAL_RAD" 1,2599,9056,1398,14756,1460 6)
LD_LIBRARY_PATH="$libs" "$qwen" --plan "${qwen_args[@]}"
LD_LIBRARY_PATH="$libs" "$mistral" --plan "${mistral_args[@]}"
```

Run the following examples **only in an authorized exclusive GPU window**
on idle gfx1151 wave32 hardware, under the host GPU lock, memory and time
limits. Run one command at a time. Repeat `--plan` with the same options
after changing the model, depth, cache or sequence length.

```bash
LD_LIBRARY_PATH="$libs" "$qwen" --check --repeat 1 "${qwen_args[@]}"
LD_LIBRARY_PATH="$libs" "$mistral" --check --repeat 1 "${mistral_args[@]}"
LD_LIBRARY_PATH="$libs" "$qwen" --repeat 4 "${qwen_args[@]}"
LD_LIBRARY_PATH="$libs" "$mistral" --repeat 4 "${mistral_args[@]}"
```

| Command | Scope and device allocation caps |
|---|---|
| `test-rad1-flashnext-hip [OPTIONS] FILE` | `--layers 1..48`, `--ids i,j,...` (up to 64), `--generate N`. Dense QSA through 2,050 positions. `--cache-pairs 10..4096` defaults to 128 packed expert pairs. Up to 128 pairs the cap is 768 MiB for one layer and 5 GiB otherwise. Larger caches have a 15 GiB cap. |
| `test-rad1-mistral5-blocks-hip [OPTIONS] FILE [IDS [COUNT [DEPTH]]]` | Depth 1..40, one token at a time by default, dense SDSA through 2,048 positions. `--cache-mib 32..10240` defaults to 768 MiB for MXFP4 pairs. Total caps are 256 MiB for one block, 5,400 MiB through the default cache size and 15 GiB above it. Without arguments this binary runs synthetic tests **on the GPU**. |

Positions count prompt tokens plus predictions minus one. Partial stacks
require one prediction and return residual diagnostics. For a one-block
smoke test, replace the example arguments with
`--layers 1 --ids 9419,0 --generate 1 "$QWEN_RAD"` or `"$MISTRAL_RAD" 1 1 1`.
For larger caches, insert `--cache-pairs 3584` or `--cache-mib 10240`
before the model arguments.

At full depth, `--resident` replaces the cache option and loads all expert
pairs. Reserve a separate authorized maintenance window with other models
unloaded for this mode. Flash-Next caps allocations at 68 GiB and still reads token and
PLE rows on the host. Mistral caps them at 58 GiB and loads token embeddings.

`--check` compares with the 0614 CPU graph. Flash-Next checks finite numeric
equality after each chunk on the first run, including the last residual
row per layer, routes, recurrent state, KV, PLE and outputs. Mistral checks
bytes per token on each run, including block streams, GDP, SDSA, routes
and emitted logits. `--repeat 1..32` resets sequence state, retains weights
and checks repeat hashes. Time separate runs without `--check`. TTFT excludes
setup, includes the first output projection and greedy pick, and includes
reset only for Flash-Next. Prompt throughput excludes the projection and
pick. Decode counts subsequent steps. These figures cover short offline
runs only. They exclude tokenization, chat templates and request handling.

The HIP adaptations use Radiance `9de96b5faed138c869a36611e8f269d229454c4c`,
Copyright 2026 Deadcode and the radiance contributors. Sources include
`arch/qwen4exp_fp8`, `arch/mistrallarge5`, `libref`, `libhalo` and
`kernelcommon/rad_gpu_fwht_gfx11.h`. The [Flash-Next](../../tests/rad1-flashnext-hip.hip)
and [Mistral](../../tests/rad1-mistral5-device.h) headers list the kernels.
Keep the [Apache-2.0 license](../../deploy/radiance/port/LICENSE),
[notices](../../deploy/radiance/port/NOTICE) and [GGML attribution](../../deploy/radiance/port/LICENSE.ggml)
with these adaptations. The surrounding fork retains its MIT license.

## RAD1 HIP profiling and alternating prompts

`[TAG_RAD1_GPU_TUNE]` DIAG 0616 uses the [same offline builds and model
limits](#rad1-hip-block-probes). Both process one token at a time by default.
The kernel changes apply to these tests only. Server, GGUF, deployment
and build defaults stay unchanged.

| Option | Shared test protocol for the full stack with a bounded expert cache |
|---|---|
| `--profile` | Use `--repeat 5`, at least two predictions and neither `--check` nor `--alt-ids`. Only the last requested decode step of run 5 records HIP events. Earlier EOS fails the profile. |
| `--alt-ids i,j,...` | Supply a different prompt B with the same length as A and `--repeat 3..32`. Every third run uses B. Each run resets sequence state and retains the expert cache. With `--check`, the first A and first B each get CPU replay. |

Mistral enforces this protocol. Flash-Next can profile the final run of
other repeat counts, permits identical A and B and accepts both options
together. Use the shared settings for comparisons. Profile the 0615 Japan
prompt with its original prediction count. For the alternating runs, add
France as B and request two predictions per prompt. Check each command
with `--plan` first. Run one command at a time under the exclusive GPU
lock and limits in an authorized window as above.

```bash
LD_LIBRARY_PATH="$libs" "$qwen" --cache-pairs 3584 --profile --repeat 5 "${qwen_args[@]}"
LD_LIBRARY_PATH="$libs" "$mistral" --cache-mib 10240 --profile --repeat 5 "${mistral_args[@]}"
LD_LIBRARY_PATH="$libs" "$qwen" --cache-pairs 2048 --check --repeat 3 \
    --alt-ids 760,6511,314,9338,369 --ids 760,6511,314,6124,369 --generate 2 "$QWEN_RAD"
LD_LIBRARY_PATH="$libs" "$mistral" --cache-mib 5120 --check --repeat 3 \
    --alt-ids 1,2599,9056,1398,10188,1460 "$MISTRAL_RAD" 1,2599,9056,1398,14756,1460 2
```

For timing, replace `--check --repeat 3` with `--repeat 11` (`AABAABAABAA`).
Keep the same 2,048 pairs for Flash-Next and 5,120 MiB for Mistral.
Record binary and model digests with standard output.
`case`, `unique_pairs` and `union_pairs` identify the input, its distinct
logical expert pairs and the cumulative set size. Check `route_hash`,
greedy IDs and full logit hashes per input across runs. Flash-Next reports
post-run route readback separately in `route_d2h_bytes`. Mistral counts
routes before slot remapping. The [event report](../../tests/rad1-hip-profile.h)
groups `calls` and `ms` by `stage`. Expect 905 labelled intervals across
18 stages for Flash-Next and 498 across 21 stages for Mistral. Their sum
`total_ms` includes queue gaps within those stages and skips host cache
servicing. Measure throughput with profiling and CPU replay off.

[Flash-Next](../../tests/rad1-flashnext-hip.hip) keeps the E4M3
hyper-connection down projection (320 × 10,240) and BF16 matrices
(4 × 10,240 and 1, 96 or 512 × 2,560) in row order. It sums FP32
products in increasing column order. Normalization computes 2,560 squares
in parallel and adds them in the original FP64 order. This adds 20,480
bytes of on-chip LDS per normalization workgroup (30,728 bytes total)
and leaves the external device allocation unchanged.

[Mistral](../../tests/rad1-mistral5-device.h)
packs affine I8 weights and BF16 scales in place at K = 4,096 or 12,288
with N divisible by 32. Its top-10 router breaks ties by lower expert ID.
The one-block Mistral `--check` also compares both packed shapes against
the raw kernel and exercises routing ties. The [Flash-Next CPU fixture](../../tests/test-rad1-flashnext.cpp)
checks the AAB schedule, pair counts and route order.

The external benchmark compared Flash-Next v3 and Mistral v2 with
their original builds. It ran the one-block check, event profile,
CPU replay and 11-run timing separately.
For the mixed prompts above, expect 1,955 distinct expert pairs across
both inputs on Flash-Next and 1,383 on Mistral. Require matching greedy
IDs, logit and route hashes, counts and misses. These short token-ID runs
showed no reliable first-run gain for Mistral.

Additional adaptations from the same Radiance revision and licenses above
use `kernelcommon/rad_gpu_fp8_wmma_gfx11.h` and
`libhalo/halo_{hc_read,gemm_fp8a8,router_sigmoid_gemm}.hip`.

## RAD1 HIP prefill

`[TAG_RAD1_GPU_BATCH]` DIAG 0617 adds `--prefill-batch 1|16` to the
[offline gfx1151 tests](#rad1-hip-block-probes). The default is one row.
Width 16 batches prompt projections within one sequence using integer
WMMA. Only valid rows advance the recurrent state, KV and routed experts,
in causal order. Decode stays single-token. The dense attention limits,
GGUF, server and build defaults stay unchanged.

| Test | Projections processed together at full depth |
|---|---|
| [Flash-Next](../../tests/rad1-flashnext-hip.hip) | U5 input and I8 output for 36 GDN and 12 QSA layers, plus QSA K and V. Each layer processes the whole prompt in tiles. GDN A/B and MoE stay per token. |
| [Mistral 5 Nano](../../tests/rad1-mistral5-blocks-hip.hip) | I8 input and output for 32 GDP and 8 SDSA blocks, plus up and down for 4 dense and 28 shared FFNs. Each tile traverses the stack. GDP A/B, SDSA indexing and routed MXFP4 stay per token. |

Use the variables above. Run each command with `--plan` first. Execute
**only in an authorized exclusive GPU window**, one command at a time
under the host GPU lock and memory and time limits. The one-layer probes
check active rows and untouched padding for lengths 1, 2, 5, 6, 7, 15,
16, 17, 32 and 64. Then compare a full 16-token prompt and one decode
step with the CPU graph.

```bash
check16=(--prefill-batch 16 --repeat 1 --check)
LD_LIBRARY_PATH="$libs" "$qwen" "${check16[@]}" --selftest-prefill --layers 1 --ids 9419,0 --generate 1 "$QWEN_RAD"
LD_LIBRARY_PATH="$libs" "$mistral" "${check16[@]}" "$MISTRAL_RAD" 1 1 1
q16=760,6511,314,6124,369,760,6511,314,6124,369,760,6511,314,6124,369,760
m16=1,2599,9056,1398,14756,1460,2599,9056,1398,14756,1460,2599,9056,1398,14756,1460
LD_LIBRARY_PATH="$libs" "$qwen" "${check16[@]}" --cache-pairs 4096 --ids "$q16" --generate 2 "$QWEN_RAD"
LD_LIBRARY_PATH="$libs" "$mistral" "${check16[@]}" --cache-mib 10240 "$MISTRAL_RAD" "$m16" 2
```

For both full-stack commands replace `"${check16[@]}"` with
`--prefill-batch 1 --repeat 2 --pair-batches --audit-states`. Require
`audit=exact checkpoints=2` for the state after prefill and after consuming
the first prediction. The comparison includes residuals, routes and both
logit vectors. For timing use `--prefill-batch 1 --repeat 6 --pair-batches`
(1, 16, 16, 1, 1, 16). Start a fresh process with `--prefill-batch 16`
for the reverse order. Use one prompt, two predictions and a bounded
cache. Omit `--check`, `--profile`, `--alt-ids` and `--resident` for pairs.

Each run resets sequence state and retains the expert cache. Changing
from token order to layer order can change which experts enter a full
cache first. Compare first runs separately. Require matching greedy IDs,
logit and route hashes. Check misses, reads and transfer bytes before
attributing a timing difference to WMMA.

On gfx1151 both models matched the CPU graphs at 16 prompt tokens.
Batch sizes 1 and 16 matched byte for byte at both checkpoints for
16, 17, 32 and 64 tokens. At 64 tokens Flash-Next touched 4,549 distinct
logical expert pairs. Even with the protected BF16 pairs held separately,
the packed pairs exceeded the 4,096-slot cache. An external experiment
raised that limit to 4,608 for this one case. This fork keeps the
4,096-slot limit.

The kernels adapt the [0612 tests](#optional-gfx1151-tests) and Radiance
`libhalo/halo_gemm_iqr.hip` and `libhalo/halo_gemm_fp8a8.hip` at the
[revision and licenses above](#rad1-hip-block-probes). External paired
timings ran both orderings for each batch comparison.

## RAD1 plain text

`[TAG_RAD1_TEXT]` DIAG 0618 reads the tokenizer directly from the two
RAD1 checkpoints. The [CPU test](../../tests/test-rad1-text.cpp) uses
C++17 and the standard library. It reads no weight planes. Without
arguments it runs synthetic fixtures. A model and file select checkpoint
checks. `--encode` prints comma-separated IDs. `--decode` writes raw UTF-8
without an extra newline. Use public test prompts only.

```bash
cmake --build build --target test-rad1 test-rad1-text
ctest --test-dir build -R '^test-rad1(-text)?$' --output-on-failure
build/bin/test-rad1-text qwen "$QWEN_RAD"
build/bin/test-rad1-text m5 "$MISTRAL_RAD"
build/bin/test-rad1-text qwen "$QWEN_RAD" --encode 'Привет'
build/bin/test-rad1-text m5 "$MISTRAL_RAD" --decode 57907,1046
```

| Model | Input rules | Generation stops | HIP limit |
|---|---|---|---|
| Flash-Next | NFC, Qwen split, no BOS | 248046, 248044 | 64 prompt tokens, 2,050 positions |
| Mistral 5 Nano | Tekken, digit groups of three from the right, one BOS (1) | 2 | 2,048 positions including BOS |

Both use ByteLevel BPE. Control spellings are plain text. User-defined
pieces such as Flash-Next `<think>` keep their vocabulary IDs. Unsupported
chains, malformed UTF-8 and out-of-range IDs fail. The decoder skips
controls, joins split characters and replaces incomplete trailing bytes
with U+FFFD. No chat template, tool protocol or server integration.

Rebuild both [HIP probes](#rad1-hip-block-probes) and use the variables
above. Pass one nonempty `--prompt TEXT` at full depth, without explicit
IDs or `--alt-ids`. Use `--prompt=TEXT` for text beginning with `--`.
Positions count encoded prompt tokens plus `--generate N` minus one.
The default N is one for Flash-Next and two for Mistral. Existing token-ID
commands are unchanged.

```bash
text_args=(--prompt 'The capital of Japan is' --prefill-batch 16 --check)
LD_LIBRARY_PATH="$libs" "$qwen" --plan "${text_args[@]}" --generate 3 --cache-pairs 4096 "$QWEN_RAD"
LD_LIBRARY_PATH="$libs" "$mistral" --plan "${text_args[@]}" --generate 6 --cache-mib 10240 "$MISTRAL_RAD"
```

`--plan` encodes before device initialization. Remove it only in an
**authorized exclusive GPU window** under the same lock, memory and
time limits, one command at a time. Setup includes table construction
and `encode_s`. TTFT excludes setup. Each run emits one `response=` JSON
record with `run`, `text` and `finish_reason` (`eog` or `length`).

The [source notes](../../tests/rad1-text/README.md) identify Radiance
`9de96b5f` adaptations, Unicode tables and local BPE changes. Retain the
[Apache-2.0 license](../../deploy/radiance/port/LICENSE),
[NOTICE](../../deploy/radiance/port/NOTICE) and [MIT license](../../tests/rad1-text/LICENSE.ggml).

## RAD1 direct engine

`[TAG_RAD1_DIRECT]` DIAG 0619 runs the [imported Radiance
engine](../../vendor/radiance/IMPORT.md) in a separate process on one
gfx1151 GPU. Both targets are optional. The ordinary `llama-server`,
GGML backends, GGUF loader and deployment settings stay unchanged.

| Knob or target | Default and scope |
|---|---|
| `LLAMA_RAD1_DIRECT` | CMake `OFF`. Set `ON` to expose the two explicit build targets below. |
| `LLAMA_RAD1_ROCM` | Defaults to `$ROCM_PATH`. The [isolated build](../../tools/rad1-direct/build.sh) uses Ninja and four jobs unless `CMAKE_BUILD_PARALLEL_LEVEL` is set. |
| `llama-rad1-direct` | Builds the [driver](../../tools/rad1-direct/driver.cpp) and its paired plugins under `build/rad1-direct/`. In-process completions, no network listener. |
| `llama-rad1-server` | Also builds the upstream [server entry point](../../vendor/radiance/core/main.cpp) as `build/rad1-direct/bin/radiance`. No service is launched or registered. |

Use the [build and run instructions](../../vendor/radiance/IMPORT.md#build-from-the-fork-root)
for the SDK, `LD_LIBRARY_PATH`, `RADIANCE_HOME`, YAML and ordinary text
inference. For the text-only benchmark, replace `vision-tower-placement: disk`
with `mm-max-patches: 0` and leave audio disabled. This build has no FFmpeg
decoder. Keep Flash-Next's separate `ngram-placement: disk` and `libavx`.
The `all_vram` policy still allows mapped tables and pinned embeddings.

The following CPU checks use the built driver, a local `CONFIG` and a
comma-separated `IDS` prompt longer than 1,024 tokens. Use only public
test data. The benchmark plan reads plugin declarations and checks ABI
compatibility before starting an engine.

```bash
driver="$PWD/build/rad1-direct/bin/llama-rad1-direct"
"$driver" --self-test
"$driver" --plan --config "$CONFIG" --bench --ids "$IDS" --shared-prefix 1024 --generate 64
```

Remove `--plan` only in an authorized exclusive GPU window. Each of four
rounds clears the prefix cache for a fresh completion, clears it again,
primes the shared prefix, then submits the full prompt. The benchmark
uses greedy decoding and ignores EOS for a fixed token count. Read
`cache_n` for actual reuse, `prompt_n` for new tokens and `startup_ms`
separately from request `ttft_ms`. The Mistral 5 Nano and Qwen3.8
Flash-Next comparison used 1,487 prompt tokens with a 1,048,576-token
configuration. Full-window quality and speed remain unverified here.

## RAD1 model profiles

`[TAG_RAD1_MODELS]` DIAG 0620 adds a [separate gfx1151 build](../../vendor/radiance-models/README.md)
with the 0605–0608 disk paths. The 0619 targets, GGUF, ordinary
`llama-server` and deployment defaults stay unchanged. These are local,
text-only profiles for one device, TP 1 and one sequence. Qwen4 also
uses one slot here, with `ngram-placement: auto`.

| Profile and API ID | Uncensored Radiance checkpoint | GPU MiB | Context limit | KV | Default proposals | Other `--draft` choices |
|---|---|---:|---:|---|---:|---|
| `flashnext` | Qwen3.8 Flash-Next IQR V4 | 90,112 | 1,048,576 (YaRN ×4) | i8 | 5 | 2, 3, 4, adaptive |
| `qwen4` | Qwen4 35B A3B IQ4R V4 | 77,824 | 1,048,576 | i8 | 2 | 1, 3, adaptive |
| `muse` | Muse Glimmer 1.5 30B IQ4R | 77,824 | 1,048,576 | i8 | 15 | — |
| `mistral5` | Mistral 5 Nano IQ8R RTN | 77,824 | 1,048,576 | fp8 | 2 | 1, 3, adaptive |
| `deepseek41` | DeepSeek V4.1 Flash 1214 | 77,824 | 8,192 | fp8 | 0 | — |
| `hy41` | Hy4.1 Flash T2 | 77,824 | 8,192 | i8 | 0 | 3 (plan only in 0620) |

These are configured limits and control settings. Full-window quality
and end-to-end HTTP performance need separate checks. For serial MTP,
`--draft adaptive` sets `draft-window: adaptive` with a ceiling of five
on Flash-Next and three on Qwen4 and Mistral. A numeric override sets
`num-speculative-tokens` for a fresh process. Only DeepSeek and Hy
accept `--draft 0` for autoregressive decoding. The driver's `--sweep`
compares multiple windows within one benchmark allocation.
The defaults retain the control depths. The first 0620 run
matched output IDs and cache counts across builds for Mistral, Flash-Next
and Muse. The combined times showed no clear speed gain. Qwen4 missed
the residency threshold, DeepSeek lacked kernels and Hy did not run in
that window.

With the full `libr3d` fallback, DeepSeek (0606, 22 input tokens) and Hy
T2 (AR, 42 input tokens) each returned four tokens. For Hy T2 inference
on 0620, keep `--draft 0`. The three-proposal DFly2.1 profile passed CPU
planning but failed at startup. The engine expected `dfly.logit_correct_*`
names for seven tensors recorded as `dfly.lc_*` in T2.

The [generator](../../tools/rad1-direct/model-config.py) pins the
[templates](../../vendor/radiance-models/profiles), checks the local
file's RAD1 v2 header and exact byte length, then writes a new private
YAML file. Verify the trusted checkpoint digest separately. It omits
placement debug logging for both disk profiles. Set `ROCM_PATH` and
`MODEL` to the SDK root and the selected local weight file. Use a fresh
build directory and an unused loopback port (1024–65535).

```bash
set -eu
out="$PWD/build/rad1-models"
bash tools/rad1-direct/build-models.sh --verify
bash tools/rad1-direct/build-models.sh "$ROCM_PATH" "$out"
(cd "$out" && sha256sum -c runtime.sha256)
profile=flashnext
CONFIG="$(mktemp -d)/model.yaml"
python3 -IB tools/rad1-direct/model-config.py "$profile" --model "$MODEL" --port 18181 --output "$CONFIG"
export LD_LIBRARY_PATH="$ROCM_PATH/lib"
export RADIANCE_HOME="$out/radiance_home"
case "$profile" in
    deepseek41) export RADIANCE_HOME="$out/optional/deepseek41:$RADIANCE_HOME:$out/optional/gfx1151" ;;
    hy41)       export RADIANCE_HOME="$out/optional/hyv4flash:$RADIANCE_HOME:$out/optional/gfx1151" ;;
esac
driver="$out/bin/llama-rad1-direct"
cpu=(env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= GPU_DEVICE_ORDINAL=)
"${cpu[@]}" "$out/bin/radiance" --check --config "$CONFIG"
"${cpu[@]}" "$driver" --plan --config "$CONFIG" --prompt "The capital of Japan is" --generate 4
case "$profile" in
    flashnext|qwen4|muse|mistral5)
        "${cpu[@]}" "$driver" --plan --config "$CONFIG" --bench --ids 1,2 --shared-prefix 1 --generate 32 ;;
esac
```

The server's `--check` parses the YAML and exits before serving. The
driver's `--plan` reads model metadata and tokenizes the prompt. For
tiered models it also scans plugin declarations. For `all_vram`, a plain
prompt plan succeeds even with an empty plugin directory. Use the extra
`--plan --bench` check above for the plugin ABI and inspect
`scanned_plugins`. Confirm actual placement and kernel selection on startup.

Use the base home alone for the four `all_vram` profiles. For DeepSeek
or Hy, put only that model's plugin (`libgg1151` or `libhy1151`) first,
then the base home with `libhalo`, then the fallback home with `libr3d`.
Adding the fallback to Qwen can change its router kernel. Both disk
profiles require mapped n-grams, a 4,096 MiB host pool and a batch cap
of 128. Flash-Next keeps its n-gram table on disk too.

Only in an **authorized exclusive GPU window**, with sufficient memory,
run one foreground process at a time. To send a single greedy
`/v1/completions` request in process, omit both `"${cpu[@]}"` and `--plan`
from the driver command. It accepts plain text, prints JSON and exits.
For a persistent loopback endpoint run
`"$out/bin/radiance" --config "$CONFIG"`. From another terminal check
`GET /health` and `GET /v1/models` before using `POST /v1/chat/completions`
with the profile ID. The server applies the model's chat template to
messages. Keep this unauthenticated endpoint private.

## RAD1 targeted profiles

`[TAG_RAD1_TARGETS]` DIAG 0621 adds `--targets` to the [model build](../../tools/rad1-direct/build-models.sh).
It patches private copies of the [driver](../../deploy/radiance/port/rad1-targets-driver.patch)
and [Hy architecture](../../deploy/radiance/port/hy41-dfly-alias.patch) for the
[pinned Radiance 2.14.0 engine](../../vendor/radiance/IMPORT.md). The
[generator](../../tools/rad1-direct/model-config.py) keeps all 17 [0620 settings](#rad1-model-profiles)
and their defaults. Pick one preset per process. Set `ROCM_PATH` to the
SDK root, `MODEL` to the matching local RAD1 checkpoint and `PRESET` to
one of the names below. Use a fresh build directory.

| `PRESET` | Profile | Setting and measured scope |
|---|---|---|
| `confidence` | Flash-Next | Radiance's confidence-based `draft-depth: adaptive` with at most five proposals, a fixed window and token verification. On two short coding prompts the median sum of fresh and cached request times fell 3.67% and 3.51% versus the original. All 24 output arrays and cache counts matched. Most of the gain came from decode. |
| `two-slot-disk` | Qwen4 | Map the n-gram table from disk. Peak GTT fell from 65,047 to 45,515 MiB versus `two-slot-auto`. Both placements returned identical IDs. Compared with the original, the port ran slower on the first prompt and changed outputs on the second. |
| `two-slot-auto` | Qwen4 | Let the engine choose placement. The tested host kept the 20,480,458,754-byte table in VRAM. Both Qwen4 variants reserve two slots with i8 KV, two proposals and `max-in-flight: 1`. All requests ran serially. |
| `hy-dfly` | Hy T2 | `--draft 3` uses DFly2.1 with the seven validated `dfly.lc_*` names. One 42-token prompt matched all 12 AR output IDs and accepted seven of 12 proposals. Peak GTT grew by 1,011 MiB. Keep `--draft 0` for AR. |

The usual timing noise is about ±1.5%. The fixed Flash-Next run came
first, with no reverse-order repeat. `--variant` requires the indicated
model and the default proposal count.
The existing `--draft adaptive` changes the window and cannot be combined
with a variant. For Hy use `--draft` alone. The following Bash example
uses an unused loopback port and checks the configuration offline.

```bash
set -eu
out="$PWD/build/rad1-targets"
bash tools/rad1-direct/build-models.sh --verify
bash tools/rad1-direct/build-models.sh "$ROCM_PATH" "$out" --targets
(cd "$out" && sha256sum -c runtime.sha256)
export LD_LIBRARY_PATH="$ROCM_PATH/lib"
export RADIANCE_HOME="$out/radiance_home"
case "$PRESET" in
    confidence) profile=flashnext; args=(--variant confidence) ;;
    two-slot-disk|two-slot-auto) profile=qwen4; args=(--variant "$PRESET") ;;
    hy-dfly)
        profile=hy41
        args=(--draft 3)
        export RADIANCE_HOME="$out/optional/hyv4flash:$RADIANCE_HOME:$out/optional/gfx1151" ;;
    *) exit 2 ;;
esac
CONFIG="$(mktemp -d)/model.yaml"
python3 -IB tools/rad1-direct/model-config.py "$profile" "${args[@]}" --model "$MODEL" --port 18181 --output "$CONFIG"
driver="$out/bin/llama-rad1-direct"
cpu=(env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= GPU_DEVICE_ORDINAL=)
"${cpu[@]}" "$out/bin/radiance" --check --config "$CONFIG"
"${cpu[@]}" "$driver" --plan --config "$CONFIG" --prompt "The capital of Japan is" --generate 12
if [[ "$profile" != hy41 ]]; then
    "${cpu[@]}" "$driver" --plan --config "$CONFIG" --bench --ids 1,2 --shared-prefix 1 --generate 32
fi
```

For an additional [graph check](../../tools/rad1-direct/test-model-graph.cpp)
in an environment without `/dev/kfd` and `/dev/dri`, build
`cmake --build "$out" --target test-rad1-declare` and run
`"${cpu[@]}" "$out/bin/test-rad1-declare" "$CONFIG"`. Append `--rows`
for the selected kernels per band. This checks
declarations, weight metadata and kernel coverage without launching
GPU kernels. Only in an **authorized exclusive GPU window**, use
`"$driver" --config "$CONFIG" --prompt "$PROMPT" --generate 64` for a plain
completion, or the [loopback instructions](#rad1-model-profiles) for chat.

The driver also accepts `--audit-tail 1472` with `--bench --ids "$IDS"
--shared-prefix 1024 --generate 64` and 1,487 prompt IDs on the stock
Mistral 5 Nano profile. It compares a restored continuation against
recomputation. Both the original and the experimental checkpoint run
diverged at that cut. The experimental Mistral plugin is excluded.
These serial checks leave 256k–1M performance, sustained sessions and
HTTP latency unverified. No service or deployment defaults change.

## RAD1 GGML expert projection

`[TAG_RAD1_MX4]` DIAG 0622. The explicit `ggml_rad1_mx4_mul_mat` builder
adds one Mistral 5 Nano expert projection to a GGML graph. Existing op
IDs stay fixed. No loader, model graph or service selects it by default.
In 0622 this op took ID 106 and raised `GGML_OP_COUNT` to 107.
[0631](#rad1-ggml-selected-mistral-experts) and [0632](#rad1-ggml-mistral-router)
append three more operations. Build the GGML
libraries and any op tables together. RPC patch marker 6 does not exclude
older peers. Keep this op local to matching backends.

Use separate contiguous I8 tensors for the original E2M1 bytes
`[K/2,N]` (low nibble first, 16-byte aligned) and E8M0 scales
`[K/32,N]`. Reject scale 255 when loading. Pass finite F32 input
`[K,B]` with 1–16 columns and `(K,N)` of `(768,4096)` or `(4096,768)`.
The builder returns null for unsupported layouts. The CPU and gfx1151
HIP implementations quantize activations in groups of 32 to E4M3FN,
accumulate in order and return BF16-rounded F32. Invalid data propagates
NaN. HIP uses the current GGML stream and pool. No split expert, routing,
cache, model-wide equivalence or speed claim is covered here.

```bash
cmake -S . -B build-cpu -DLLAMA_BUILD_TESTS=ON -DGGML_BACKEND_DL=OFF -DGGML_HIP=OFF
cmake --build build-cpu --target test-rad1-ggml
ctest --test-dir build-cpu -R '^test-rad1-ggml$' --output-on-failure
build-cpu/bin/test-rad1-ggml --cpu "$MODEL"

cmake -S . -B build-hip -DLLAMA_BUILD_TESTS=ON -DGGML_BACKEND_DL=OFF -DGGML_HIP=ON \
  -DGGML_HIP_GRAPHS=OFF -DGGML_HIP_RCCL=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1151
cmake --build build-hip --target test-rad1-ggml-hip
build-hip/bin/test-rad1-ggml-hip --plan "$MODEL"
```

The [CTest](../../tests/test-rad1-ggml.cpp) uses synthetic planes only.
`--plan` reads the catalog and 3,342,336 bytes of block 5 expert 0,
then hashes the 0614 scalar reference without opening a device. In an
**authorized exclusive GPU window** use `--gpu "$MODEL"` in place of
`--plan "$MODEL"` with one visible gfx1151 device. This also runs the
synthetic cases. Both `--cpu` and `--gpu` compare the two real matrices
at B=1 and 3 through direct execution and automatic scheduler placement,
check the selected backend and verify a downstream GGML scale. The
`rad1_ggml=` record counts only real projections. The 8 MiB cap covers
graph tensors including weights, excluding backend scratch and runtime.

On Mistral 5 Nano IQ8R RTN both CPU and gfx1151 HIP matched the 0614
scalar result bit for bit on all 38,912 values per backend across four
direct and four scheduled graphs. The reference hash for the four
distinct inputs was `82f68d4dffe5abf4`.

## RAD1 GGML selected expert

`[TAG_RAD1_EXPERT]` DIAG 0623. The [model helper](../../src/models/rad1-mistral5-expert.h)
builds the 11 nodes of one Mistral 5 Nano routed expert. The two
[MXFP4 projections](#rad1-ggml-expert-projection) share a graph.
Between them it computes `16*tanh(up/16)`, rounds to BF16, applies
ReLU, squares and rounds to BF16 again. Both round trips return F32
storage. The input is a contiguous finite F32 latent matrix `[768,B]` for
1–16 columns. The caller supplies four validated canonical plane tensors.
Routing, reduction across experts, latent normalization and the server
are outside this helper. It adds no GGML operation or public ABI.

Use the CPU and HIP configurations from [0622](#rad1-ggml-expert-projection).

```bash
cmake --build build-cpu --target test-rad1-ggml-expert
ctest --test-dir build-cpu -R '^test-rad1-ggml-expert$' --output-on-failure
build-cpu/bin/test-rad1-ggml-expert --cpu "$MODEL"
cmake --build build-hip --target test-rad1-ggml-expert-hip
build-hip/bin/test-rad1-ggml-expert-hip --plan "$MODEL"
```

The [synthetic CTest](../../tests/test-rad1-ggml-expert.cpp) needs no model.
`--plan` hashes the scalar reference for block 5 expert 0 without opening
a device. In an **authorized exclusive GPU window**, use `--gpu "$MODEL"`
in place of `--plan "$MODEL"`. Both `--cpu` and `--gpu` compare all 65,280
finite BF16 activation inputs twice, first preserving every intermediate
to prevent fusion, then allowing default fusion. The three expert tests
use real weights and deterministic latent inputs at B=1, 3 and 16.
They compare the projection and activation tensors bitwise against
the 0614 scalar result and verify placement of every scheduled node.

On Mistral 5 Nano IQ8R RTN both CPU and gfx1151 HIP passed the activation
sweep in both modes. Each backend matched all 327,680 intermediate and
30,720 final values across three direct and three scheduled graphs.
The reference hash was `144f11397b6bd003`. These results cover the expert
stage only. A separate checkpoint test in the same window failed its
log validation. Full-model parity and speed remain unverified here.

## RAD1 numeric prompts

`[TAG_RAD1_ID_PROMPT]` DIAG 0624. The [optional CPU rebuild](../../tools/rad1-direct/build-id-prompt.py)
takes a completed [0621 --targets build](#rad1-targeted-profiles) and a fresh output directory.
Its [overlay](../../tools/rad1-direct/id-prompt.patch) changes three host
objects in private copies of two archives. It relinks only the direct
driver. Use the original build to revert. The imported source, server
executables, plugin binaries and normal GGUF build remain unchanged.

Use trusted, immutable local builds as inputs. The helper verifies the
overlay and selected sources, then uses the existing compile and link
commands, objects and archives. Verify the input builds independently.
Each invocation needs a new directory outside the input trees.

```bash
export LD_LIBRARY_PATH="$ROCM_PATH/lib"
python3 -IB tools/rad1-direct/build-id-prompt.py "$base" "$out"
```

The [paired CPU tests](../../tools/rad1-direct/test-id-prompt.cpp) require
an external 0623 Flash-Next session fixture. This checkout and the image
omit that fixture. If available, set `session` to its build directory.
The [helper](../../tools/rad1-direct/build-id-prompt.py) lists the required
source hashes. The ordinary driver build above runs without the fixture.
`--session` links its `driver.o` and uses `src/{driver.cpp,session.h,session-replay.h}`.
`--bench` runs the tests with the fixture's `confidence.yaml` pointing to
the local RAD1 checkpoint. Use a separate fresh `bench_out` directory.

```bash
taskset -c 3 nice -n 10 python3 -IB tools/rad1-direct/build-id-prompt.py \
    "$base" "$bench_out" --session "$session" --bench "$session/confidence.yaml"
```

The JSON reader constructs flat integer arrays of at least 256 values
directly after checking the value and depth limits. Other shapes and
tight limits use the original traversal. The OpenAI `/v1/completions`
handler skips detokenizing numeric prompts when `echo` is off. Public
parser results, `echo`, native `/completion`, validation and token IDs
are checked separately. Neither sampling nor model computation changes.

The probes link the same test object against each version. The real
router passes the request to a synchronous test scheduler. No listener
or GPU starts. `samples.jsonl` records six paired samples in alternating
order. Each process warms up once on a 4096-ID repository sample and
four simulated edit turns from the 0623 fixture, then repeats the series.
`body_ms` covers constructing and dumping JSON. `json_ms` measures a
separate bounded parse and destruction. `submit_ms` runs from dispatch of
a completed body to entry into the scheduler, including parsing and any
`decode_ms`. Peak RSS includes the tokenizer and all fixtures. The test
excludes front-end routing, queuing, prefix lookup, inference and TTFT.

At 1,047,721 IDs on a single Ryzen AI Max+ 395 core, median `submit_ms`
fell from 55.60 to 16.14. Across the six pairs the savings ranged from
38.96 to 39.87 ms. End-to-end performance requires a separate run.

## RAD1 Mistral aligned checkpoint

`[TAG_RAD1_M5_ALIGNED]` DIAG 0625. **Experimental only. Continuations
can change.** The [builder](../../tools/rad1-direct/build-m5-aligned.py)
applies the [four-file overlay](../../tools/rad1-direct/aligned.patch)
to private copies of the [0621 --targets sources](#rad1-targeted-profiles).
The 0624 comments in the overlay identify the original experiment.
This keeps the measured source bytes without its capture hooks or the
unrelated [numeric prompt changes](#rad1-numeric-prompts).

Use Python 3.11+, GNU patch, the original toolchain and a trusted,
immutable 0621 Ninja build. The helper reuses its compile and link
commands, objects, precompiled headers and archives. It checks the
original and patched sources, the core archive, a control relink and
SHA-256 of every output binary. A different toolchain can fail these checks. Use a fresh
output directory. The optional `--fixed "$fixed"` selects the exact five
kernel libraries in the external 0622-fixed build. The example uses
the 0621 kernels, whose `libhalo.so` has a different file hash.
The [v85 image recipe](../../deploy/image/README.md) rebuilds the same
overlay on new 0624 archives using a separate helper.

```bash
tool=tools/rad1-direct/build-m5-aligned.py
export ROCM_PATH
nice -n 10 python3 -IB "$tool" build "$base" "$out"
(cd "$out" && sha256sum --strict -c runtime.sha256)
python3 -IB "$tool" replay "$out" --self-test
ids=$(python3 -c 'print(",".join(["1"] + ["1046"]*1568))')
python3 -IB "$tool" replay "$out" --plan --model "$MODEL" --ids "$ids" --shared-prefix 1472
```

These commands hide all GPUs. The last line checks geometry, RAD1
metadata, plugin declarations and the driver plan with synthetic IDs.
It checks the first 16 MiB of the 59,214,630,912-byte Mistral 5 Nano
checkpoint, covering the header and catalog.
Verify the weights separately against SHA-256
`256aa40b5619f7c31e446a2098ddf9fdf33d060d0ca3de08fec06c8cc8f62bdc`.
The helper checks the seven-file runtime against its local ledger and
constructs the only accepted configuration from the pinned text profile.
It uses TP1, one sequence, all-VRAM placement, FP8 KV, 1,048,576 positions,
1024 tokens per batch, nearest checkpoints every 1024 tokens, two slots,
a 512 MiB prefix cache and `prefill-span: 2`. One MTP layer supplies two
proposals with fixed depth, a fixed window and token verification coupled
to the drafter. Keep the output private and immutable.

Only in a guarded maintenance window with one idle gfx1151, use real
raw IDs beginning with BOS 1 and replace `--plan` with `--gpu` to run the
in-process benchmark. No listener starts. The 0621 driver resets the
cache, generates once cold, resets again, primes the shared prefix and
replays the prompt. It repeats this sequence four times. Compare the
reported cache counts and generated IDs. A qualifying warm request
can now take a snapshot **64 tokens after its restored position**.
The launcher limits priming to multiples of 16 from 1280 onwards and
requires another 65–128 IDs ending off the 16-token grid before 2048.
For example, 1472 shared IDs and 1569 total permit a snapshot at 1536.
The scheduler also requires a normal external tail at least that deep.
Cold, mixed, explicit history and media requests do not use this cut.
Each of the 64 tokens advances GDP by three substeps, preserving the
64-substep block boundary. The stage takes 30,572,544 bytes.

Both kernel variants passed the offline driver self-test and plans
for all six recorded input histories. The three recompiled objects
matched all 532 executable sections of their instrumented-build
counterparts. The two core objects normalize paths in diagnostic strings.
The Mistral plugin and five `--fixed` kernel files matched byte for byte.

The stock driver's next round resets the cache. It cannot verify the
new snapshot's restoration or reproduce the instrumented three-turn
experiment. In that experiment, the first warm turn matched the uncut
control's 64 logit hashes on three prompts. The following turn changed
logits on all three and tokens on two. The external-cut control used
the same instrumented engine. These results do not establish production
equivalence or performance for this standalone build.

Always use the launcher with its matching core and plugin. An older
scheduler can request cuts the new plugin rejects. To revert, select
the original 0621 build and its own plugin directory. Existing drivers,
servers, GGML builds and deployment settings stay unchanged.

## RAD1 chat history

`[TAG_RAD1_CHAT_HISTORY]` DIAG 0628. The [build helper](../../tools/rad1-direct/build-chat-history.py)
relinks an opt-in direct server and driver over [0624](#rad1-numeric-prompts).
It uses a trusted, complete [0621 Ninja build](#rad1-targeted-profiles)
with `--targets`, its dependency records and compile commands. Choose a new
directory outside the source and build trees. The imported source stays
untouched. The probes run offline with real tokenizer data and synthetic chat.

```bash
export LD_LIBRARY_PATH="$ROCM_PATH/lib"
python3 -IB tools/rad1-direct/build-chat-history.py "$base" "$out" --probes
for arm in stock delta; do
    printf '0\n1\n2\n' | "$out/bin/test-$arm" flashnext "$MODEL" 1048576 "$out/$arm.ids" varied
done
cmp "$out/stock.ids" "$out/delta.ids"
```

Set `MODEL` to the corresponding checkpoint. Other probe names are
`qwen4`, `muse`, `deepseek41`, `hy41` and `mistral5`. On startup the
[probe](../../tools/rad1-direct/test-chat-history.cpp) checks boundary
cases and writes token IDs and history lengths to the specified file.
Keep it private. Each input line selects one timed turn, with 0 for the
request, 1 for a tool reply, 2 for an edit and 3 for a separate request
with the tokenizer segment cache cleared. For the [paired comparison](RAD1-BENCHMARKS.md#chat-parsing-on-the-cpu),
keep both probes alive and alternate their order on one CPU.

For text-only chat the [overlay](../../tools/rad1-direct/chat-history.patch)
records a token count only at a whole fragment boundary before a matching
generation suffix. It accounts for protected spans, all eligible special
token overlaps and the optional leading BOS. Ambiguous cuts retain the
original prefix check. Oversized input is rejected before 32-bit offsets
can wrap. Empty native tokenization cannot turn into a BOS-only request.
No model inference, scheduler or HTTP timing is covered by this check.

## RAD1 catalog API

`[TAG_RAD1_LOADER]` DIAG 0629. The [public C API](../../include/llama.h)
recognizes RAD1 by its magic bytes. Use `llama_rad1_open(path)` on a
single local RAD1 v2 file. It validates the catalog without uploading
weights or initializing a backend. Inspect the returned catalog through
`llama_rad1_get_info` and the indexed metadata, tensor, plane, token, merge
and tokenizer-step queries. Views borrow storage until `llama_rad1_free`.
Shape and dtype describe the file layout. Plane offsets are absolute.
For `llama_rad1_read`, supply a **plane-relative** offset and a length
from 1 byte to 128 MiB. Serialize reads on the same catalog.

This handle has no inference context. The model loader rejects RAD1
inference and reports malformed RAD1 without retrying as GGUF.
The [loader test](../../tests/test-rad1-loader.cpp) exercises valid and
malformed inputs and checks real checkpoint tables when given paths.

```bash
cmake -S . -B build-cpu -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_COMMON=ON \
    -DLLAMA_BUILD_TESTS=ON -DGGML_HIP=OFF -DGGML_VULKAN=OFF
cmake --build build-cpu --target test-rad1-loader test-rad1 test-gguf
ctest --test-dir build-cpu -R '^(test-rad1(-loader)?|test-gguf)$' --output-on-failure
build-cpu/bin/test-rad1-loader "$MODEL"
python3 -IB tests/rad1-reference.py --check build-cpu/bin/test-rad1 "$MODEL"
```

The [independent Python comparison](../../tests/rad1-reference.py)
matched 3,170,605 rows from the shared reader's diagnostic dump across
[six checkpoints](../../deploy/rad1/MODELS.sha256). The dump includes
sampled plane data. This checks catalog structure and selected bytes.
Verify each complete file against its checksum before use.

## RAD1 vocabulary only

`[TAG_RAD1_VOCAB]` DIAG 0630. With the [catalog API](#rad1-catalog-api)
available, `llama_model_load_from_file` can also load the embedded
ByteLevel BPE tokenizer from a single RAD1 v2 file. Use a path and
explicitly request vocabulary-only mode. Check for a null return.

```cpp
auto params = llama_model_default_params();
params.vocab_only = true;
if (auto * model = llama_model_load_from_file(path, params)) {
    const auto * vocab = llama_model_get_vocab(model);
    const char * tmpl = llama_model_chat_template(model, nullptr);
    // Use vocab and the borrowed template before freeing model.
    llama_model_free(model);
}
```

See the [tokenizer notes](../../src/rad1-text/README.md) for UTF-8,
special tokens and short-buffer handling. Check `INT32_MIN` before
negating a size result. The API returns the stored template. Rendering
it and applying chat-specific end conditions are separate tasks. RAD1
split paths, open `FILE *` handles, GGUF overrides, saving, context
creation and inference remain unsupported. The explicit GGUF split API
now checks that the supplied path count matches the file declaration.

For an offline comparison, use a shared Linux build from [0629](#rad1-catalog-api)
and C++20 for the [original scalar tokenizer](../../tests/rad1-vocab-donor.sh).

```bash
cmake --build build-cpu --target test-rad1-loader
bash tests/rad1-vocab-donor.sh build-cpu "$MODEL"
```

The [differential test](../../tests/rad1-vocab-donor.cpp) checked every
token spelling, token piece and EOG flag, the full template bytes, both
BOS and special-token parsing options and all four detokenization flag
combinations. These are counts of test inputs and calls, including
repeated options. They give no evidence of model output quality.

| Checkpoint | Tokens | Template bytes | Inputs | Encodes | Decodes |
|---|---:|---:|---:|---:|---:|
| Flash-Next | 248,077 | 9,004 | 590 | 2,360 | 9,440 |
| Qwen4 | 248,077 | 11,895 | 590 | 2,360 | 9,440 |
| Muse | 202,048 | 17,153 | 2,606 | 10,424 | 41,696 |
| DeepSeek | 129,280 | 17,076 | 1,841 | 7,364 | 29,456 |
| Hy | 120,832 | 17,234 | 1,390 | 5,560 | 22,240 |
| Mistral | 262,144 | 8,625 | 1,558 | 6,232 | 24,928 |
| Total | 1,210,458 | 80,987 | 8,575 | 34,300 | 137,200 |

## RAD1 GGML selected Mistral experts

`[TAG_RAD1_M5_GATHER]` DIAG 0631. The [model helper](../../src/models/rad1-mistral5-expert.h)
builds ten [0623 experts](#rad1-ggml-selected-expert) on one input and
reduces their outputs in slot order. All rows use the same ten distinct
expert IDs in 0–511. Provide contiguous F32 latent rows `[768,B]`, B=1–16,
and F32 route weights `[10,B]`. Each row can have different weights.
In 0631 the [GGML operation](../../ggml/include/ggml.h) took ID 107,
bringing `GGML_OP_COUNT` to 108. Existing IDs and `GGML_MAX_SRC` stay
fixed. Rebuild consumers and backends together. RPC patch marker 7 does
not enforce peer compatibility.

`ggml_rad1_m5_gather` builds two nodes. The first accumulates slots 0–7
using ordered F32 FMA and keeps the partial sum in F32 (3,072 bytes per
row). The second continues with slots 8 and 9 and rounds once to BF16,
stored as F32. The [gfx1151 kernel](../../ggml/src/ggml-cuda/rad1-mx4.cu)
uses GGML's stream. Both kernels pass pointers directly without packing
the ten projections or adding a host synchronization.

Build the [test](../../tests/test-rad1-ggml-expert.cpp) with the CPU or HIP
configurations from [0622](#rad1-ggml-expert-projection). For the measured
host build set `GGML_HIP_GRAPHS=ON` at configure time and disable graph
capture at runtime. Use the Mistral 5 Nano IQ8R RTN file as `MODEL`.

```bash
cmake --build build-cpu --target test-rad1-ggml-expert
build-cpu/bin/test-rad1-ggml-expert --moe-cpu
build-cpu/bin/test-rad1-ggml-expert --moe-cpu "$MODEL"
cmake --build build-hip --target test-rad1-ggml-expert-hip
build-hip/bin/test-rad1-ggml-expert-hip --moe-cpu "$MODEL"
```

With a single idle gfx1151 in a guarded GPU window, use
`GGML_CUDA_DISABLE_GRAPHS=1 build-hip/bin/test-rad1-ggml-expert-hip --moe-gpu "$MODEL"`.
Both `--moe-gpu` and the older `--gpu` open the GPU.
See the [hardware result](RAD1-BENCHMARKS.md#ten-mistral-experts-on-gfx1151)
for the scope of this check.

## RAD1 GGML Mistral router

`[TAG_RAD1_M5_ROUTE]` DIAG 0632. [`build_routed`](../../src/models/rad1-mistral5-expert.h)
takes a BF16 pre-attention shortcut `[3072,B]`, a BF16 gate
`[3072,512]`, F32 correction `[512]` and the matching F32 latent
`[768,B]`. Provide 1–8 rows. The caller computes both inputs from the
same incoming residual streams. After the weighted sum the caller still
owns latent normalization and output projection.

* `ggml_rad1_m5_route` computes wave32-ordered F32 logits, a sigmoid per
  expert, then the ten largest corrected scores per row. Lower IDs win
  ties. The weights use the original sigmoid scores normalized in slot
  order with gain 3.16. One contiguous F32 tensor holds all weights
  `[10,B]`, exactly representable IDs `[10,B]`, then logits `[512,B]`.
  Following the 0615 device reference, HIP evaluates `exp` in double
  and rounds it to F32 before adding one. It divides in double before
  rounding to F32 to avoid an approximate device reciprocal. Upstream
  `halo_fast_sigmoid` uses `expf`, so last bits may differ.
* `ggml_rad1_mx4_mul_mat_id` reads the ID view and an I32 `[512]`
  logical-to-resident map. Both projections use the same map. Stack
  the [0622 planes](#rad1-ggml-expert-projection) along a third
  dimension of 1–512 residents. Supply the ten selected experts for
  every row. The builder checks layout and alignment. The kernel checks
  the ID and resident index before reading weights. Bad ranks yield
  IDs of −1 and NaN weights. Unmapped or invalid IDs yield NaN rows.
* Two indexed projections with the routed activation produce
  `[768,B,10]`. The [0631 gather](#rad1-ggml-selected-mistral-experts)
  consumes views in routing order. No host step selects experts or
  copies routes between nodes.

The appended operation IDs are 108 and 109. `GGML_OP_COUNT` is 110.
Existing operation IDs, tensor layout and `GGML_MAX_SRC` stay fixed.
Rebuild all backends and consumers together. RPC patch marker 8 does
not enforce peer compatibility. Keep these operations local.

Build the [test](../../tests/test-rad1-ggml-expert.cpp) as for
[0622](#rad1-ggml-expert-projection), with `GGML_HIP_GRAPHS=OFF`.
Set `MODEL` to the [Mistral IQ8R RTN file](../../deploy/rad1/MODELS.sha256).

```bash
cmake --build build-cpu --target test-rad1-ggml-expert
build-cpu/bin/test-rad1-ggml-expert --route-cpu
build-cpu/bin/test-rad1-ggml-expert --route-cpu "$MODEL"
cmake --build build-hip --target test-rad1-ggml-expert-hip
build-hip/bin/test-rad1-ggml-expert-hip --route-cpu "$MODEL"
```

Only in a guarded window on one idle gfx1151, run
`build-hip/bin/test-rad1-ggml-expert-hip --route-gpu "$MODEL"`.
See the [scope of the comparison](RAD1-BENCHMARKS.md#per-token-mistral-routing).
Without a model both route modes exercise synthetic weights and inputs.

## v86

`[TAG_RAD1_V86]` · 0634. [Packaged entry points](../../deploy/rad1/README.md).
The text profiles keep `/opt/rad1/serve` as their default. Choose
`/opt/rad1/serve-history` explicitly for 0628 on the nine standard
profiles. Use `/opt/rad1/ggml moe` or `/opt/rad1/ggml route` for the
two new diagnostics. The image retains its GGUF entry point. Build
libllama separately from this checkout for 0629 and 0630.

The separate 1M media gateway uses `LLAMA_S1_LONG_IMAGE` at `:v86`.
Other profiles use `LLAMA_S1_IMAGE` at `:v86` or `:v86k` for the 780M.
Start fresh GGUF slots under `v86/`. Local `BUILD=1` still builds
`s1-v85-gateway` or `s1-server`. The [complete v86 build](../../deploy/image/README.md#build-and-verify-v86)
also packages the direct text engine and GGML diagnostics.

## v85

`[TAG_S1_RAD_V85]` · 0626. The default 1M gateway still uses
`LLAMA_S1_LONG_IMAGE`, now `:v85`. Other profiles use `LLAMA_S1_IMAGE`,
now `:v85` or `:v85k` for the 780M. Keep GGUF slots in fresh `v85/`
directories. With a local `llama-s1:` tag, `BUILD=1` builds
`s1-v85-gateway` for the gateway or `s1-server` for GGUF.

For an isolated text run, [select](../../deploy/rad1/README.md)
`RAD1_PROFILE`, `RAD1_MODEL` and `RENDER_GID` in the dedicated Compose file.
Only `mistral5-aligned` selects the optional 0625 pair. Its continuations
can change. The [full image build](../../deploy/image/README.md) uses
[build-id-prompt-server.py](../../tools/rad1-direct/build-id-prompt-server.py)
to relink the 0621 server and driver with 0624 in a fresh directory.
`--aligned` additionally rebuilds the two core objects and the matching
Mistral plugin. GGML graphs run only via the separate diagnostic targets.

### RAD1 performance measurements

`[TAG_RAD1_BENCHMARKS]` · DOC 0627. The [benchmark guide](RAD1-BENCHMARKS.md)
records the draft settings, prefix reuse and timing boundaries for the
[README results](../../README.md#rad1-performance-on-gfx1151). All measurements
use existing settings. No runtime options or defaults changed.

## v83 and v84

| Control | Default and scope |
|---|---|
| `BRAIN_MODEL`, `BRAIN_CTX` | `[TAG_S1_RAD_DEFAULT]` Setup selects `radiance` and `1m`. Use `256k` for native. `qwen38` and `qwen4` select GGUF. The old `524k` command still selects GGUF. |
| `RAD_MODEL`, `RENDER_GID` | Absolute .rad path and render group. Setup derives them from the model directory and the device. |
| `LLAMA_S1_LONG_IMAGE` | Radiance 1M, defaults to `vahpetr/llama-cpp-s1-fork:v84-long`. `LLAMA_S1_IMAGE` controls other images. |
| `RAD_CHAT_DEFAULTS=qwen38-fast` | `[TAG_V84_RAD]` Flash-Next gateway sampling defaults. Explicit request fields take precedence. |
| `RAD_LONG_CHAT=1` | `[TAG_V84_RAD]` SCHED. Only on the long image for a matching Flash-Next YAML hash. |
| `DS41_PLUGIN`, `DS41_ENGINE` | `[TAG_S1_DS41_RAD]` Read-only binds for [two local outputs](../../deploy/radiance/port/README.md). |
| `HY41_MODELS_DIR`, `HY41_UID`, `HY41_GID` | `[TAG_HY41_DFLY]` [Hy GGUF](../../deploy/hy41/README.md) files and container identity. |
| `--spec-type draft-dfly --spec-draft-n-max 3 --spec-draft-sampling greedy` | COMPOSITION. Only the separate Hy server. |

## v82

No new switches. The 1M Flash-Next example keeps `LLAMA_SPARSE_KV_RESERVE_MIB=8192`
and checks headroom even when the next operation needs no more KV pages.
The [idle-slot recovery path](RELEASE-NOTES.md#v82) uses the existing RAM, GTT,
swap and pressure limits. On servers with `--metrics`, look for the
`llamacpp:sparse_kv_` counters. Their labels contain only fixed stages and constraints.

## v81

The five Compose profiles keep the [v80 engine settings](#v80). For the separate
[DeepSeek server](../../deploy/image/README.md), pass overrides only to that container.

| Setting | Default | Scope |
|---|---|---|
| `LLAMA_DSV41_KV_VULKAN` | Unset | LOSSY. `qdq` rounds through the low-bit format and stores 640 reconstructed FP32 values per compressed row (2,560 bytes). `packed` reads [356-byte rows](https://github.com/vahpetr/llama.cpp-s1-fork/blob/e73911744248162d8e3eb85e1a0ec695f29cc34e/docs/s1/KV_NATIVE.md) directly in Vulkan. Both change numerical precision. |
| `LLAMA_MOE_CACHE_RETENTION` | `128` | SCHED. Experimental alternative retention intervals for fixed expert banks. See [policy limits](https://github.com/vahpetr/llama.cpp-s1-fork/blob/e73911744248162d8e3eb85e1a0ec695f29cc34e/docs/s1/MOE_POLICY.md). |
| `LLAMA_MOE_CACHE_SHADOW_POLICY` | Unset | DIAG. Simulates alternatives on the observed accesses. Its estimates do not measure throughput. |

The tested sparse KV settings used one sequence, an 8,192-token context and
32-token microbatches. See [the comparison](RELEASE-NOTES.md#v81) before enabling
either precision mode.

## v80

| Setting | Enabled in v80 examples | Scope |
|---|---|---|
| `LLAMA_SPARSE_KV_RESERVE_MIB=8192` | 1M Flash-Next | Keep at least this much host memory available after a projected allocation. The independent GTT, PSI, swap and file-cache checks still apply. |
| `--no-chat-input-special` and `LLAMA_CHAT_INPUT_BPE=1` | Native Qwen4 | Protect structured input and allow conservative byte-BPE joins between trusted control tokens. Keep explicit authorization for tools. |
| `LLAMA_PREFIX_CHECKPOINT` | Off | Experimental retention of selected earlier boundaries. A different prefill split can change later token IDs. |
| `LLAMA_CACHE_COST` | Off | Experimental cost comparison for eligible disk reads with a resident alternative. |
| `LLAMA_PREFIX_COMPATIBLE`, `LLAMA_PREFIX_RAM_MIB` | Off | Experimental single compatible prefix, subject to a host budget, layout and checkpoint checks. |

Use `shadow` to observe a policy and `active` to request it only after comparing real
requests, token IDs and resource cost. The server may reject unsupported layouts.
Set a positive `LLAMA_PREFIX_RAM_MIB` for the compatible-prefix policy.
Leave `LLAMA_PREFIX_COMPATIBLE` unset to try the older checkpoint policy.
For routine operation leave the experimental variables unset. See the
[deployment](DEPLOY.md) and [failure handling](RELEASE-NOTES.md#v80) guides.

## v79

The following settings describe the v79 deployment profiles and carry forward where unchanged.
For the original defaults of earlier releases see the tables below.

| Setting | Enabled in v79 examples | Scope |
|---|---|---|
| `LLAMA_S1_BIND` | `127.0.0.1` | Published address for both Flash-Next profiles and the hands. Qwen4 uses `QWEN4_BIND` and Muse uses `MUSE_BIND`. |
| `LLAMA_KV_SPARSE=1` | Flash-Next 1M | SCHED. Bind Vulkan target KV in steps of 8192 tokens. Requires a supported single-device layout, `LLAMA_GTT_USED_PATH`, `LLAMA_GTT_ADMISSION_MIB` and [host headroom](../../deploy/README.md#sparse-kv-on-the-1m-flash-next-profile). This controls storage independently of QSA. |
| `LLAMA_DISK_CACHE_DIRECT_BLOCK=1` | Flash-Next 1M | Read whole KV blocks into the destination and validate before use. Split or unsupported reads use the regular buffered path. |
| `LLAMA_Q38_CKPT_OVERLAP=1` | Flash-Next 1M | Overlap bounded checkpoint reads with binding sparse target memory on eligible cold disk restores. |
| `LLAMA_Q38_CKPT_RECYCLE=1` | Flash-Next 1M | Reuse a retired compatible host checkpoint buffer after handling the displaced record. |
| `LLAMA_TOOL_PREFILL=1` | Flash-Next 1M | Accept eligible lightweight checkpoint hints from a cooperating client. Ordinary chat requests do not initiate speculative tool processing. |
| `--no-chat-input-special` | Flash-Next brain and Muse | Treat supported structured input spans as text. The template still supplies control tokens. This is not an authorization boundary. |
| `LLAMA_MUSE_SLOT_EXACT=1` | Muse | Save and restore local SWA ring layout for supported target and draft states. Use `-lv 4` and check `muse_slot_exact: enabled=1`. |
| `LLAMA_DFLASH_DEV=0` | Muse | Host path for DFlash2. Short-window `LLAMA_MUSE_SWA_APPEND` is unset. |

### Experimental tool processing

The public profiles leave `LLAMA_Q38_TOOL_PP`, `LLAMA_Q38_TOOL_DELTA` and
`LLAMA_Q38_TOOL_CANCEL` unset. Even with all three set to `1` on a compatible 1M
Flash-Next layout, the server checks ownership and actual aligned input before accepting
one non-final block of 2048 positions. The prefix and new input together must fit in
524288 tokens, with 4097–32768 new tokens. The protected client requires
`/props.tool_prefill` version 1, delta mode, one slot and the two explicit WebUI settings
`q38ToolPrefill` and `q38ToolAdaptive`. Its timing rule only considers estimates through
131008 tokens. Cancellation is cooperative. A failed match must restore the original state.
Do not grant tool permissions on the basis of text returned by the model.

## v78-qwen4 brain profiles

| Setting | Default | Effect |
|---|---|---|
| `BRAIN_MODEL` | `qwen38` | Select `qwen4` in `deploy/s1/setup-brain.sh` to provision native Qwen4. |
| `QWEN4_CTX` | `1048576` | Native Qwen4 context length in tokens. |
| `QWEN4_BIND`, `QWEN4_PORT` | `127.0.0.1`, `8000` | Host address and port for the Qwen4 service. |
| `QWEN4_VISION` | `1` | Load the Q8_0 vision projector. Set to `0` for text only. |
| `QWEN4_MTP` | `0` | Set to `1` to use the Q4_0 MTP head with up to five draft tokens. |
| `QWEN4_MTP_P_MIN` | `0.7` | Minimum draft probability with Qwen4 MTP enabled. |
| `QWEN4_MTP_CATCHUP_ATTN`, `QWEN4_MTP_DEVICE_ROWS` | `0`, `0` | Opt in to full draft catch-up attention or on-device prefill rows. |
| `GGML_VK_FORCE_FA_FLIP` | unset | Experimental engine variable. Passing `kvsep` to the server opts into staged flash attention for supported dense gfx1151 prefill shapes. On Qwen3.8 it slowed PP512 by 0.48–3.74% and changed the greedy continuation at three measured depths. |

## Server flags

| flag | default | effect | class | prod |
|---|---|---|---|---|
| `--qsa-ratio N` | -1 | -1 = QSA ratio from the GGUF, 0 = force dense attention, N = force ratio N on every full-attention layer that has indexer tensors | LOSSY vs dense (it is the sparse-attention switch) | 4 |
| `--kv-graph-span N` | 0 | size the worst-case compute reserve for N KV cells instead of the full cache; bigger batches regrow on demand | SCHED | 0 (full span: flat memory) |
| `--cache-disk DIR` | off | disk tier of the prompt cache: an evicted conversation is written to DIR and loaded back; one server per DIR | EXACT (gated: identical continuation) | per profile |
| `--cache-disk-gib N` | 200 | quota; over it the entry with the lowest re-prefill seconds per GiB is deleted | SCHED | 200 |
| `--cache-disk-min-tokens N` | 8192 | only prompts this long go to disk | SCHED | 4096 |
| `--cache-disk-ttl-days N` | 14 | delete entries unused this long (0 = never) | SCHED | 14 |
| `--cache-disk-ckpt-ratio F` | 0.125 | keep a stored recurrent checkpoint when its gap is >= F x its distance to the conversation end | SCHED | 0.125 |
| `--cache-disk-ckpt-max N` | 32 | stored checkpoints per conversation (113 MiB each for this model) | SCHED | 32 |
| `--cache-disk-ckpt-semantic N` (env `LLAMA_ARG_CACHE_DISK_CKPT_SEMANTIC`) | 16 | 0255 (v63 63.2, `[TAG_SEMANTIC_CKPT]`): per conversation, also keep the newest N stored recurrent checkpoints that sit at a message boundary of the prompt (a user turn start, or within 16 tokens of the end of the system prompt, of a tool result or of a turn's input), on top of the `--cache-disk-ckpt-ratio` depth schedule; older ones fall back to the depth rule. Only checkpoints the prompt processing already makes are kept (no extra ubatch split). A branch or an edited turn that diverges just after such a boundary restores it instead of an older depth checkpoint; the stored checkpoints are consulted only when the divergence is more than `--checkpoint-min-step` past the newest RAM checkpoint. 0 = off (the v62 schedule). `GET /disk-cache` shows `ckpt_semantic` and `deep_semantic` (the latter counts newly written semantic files, not existing ones re-tagged). Not in the disk-cache key. Lower it if disk bytes per conversation matter more than branch TTFT | EXACT (only which existing checkpoints stay on disk) | - (= 16) |
| request field `cache_pin: {"tokens": N}` | absent | 0256 (v63 63.2, `[TAG_CACHE_PIN]`): on a completion / chat request, keep a recurrent checkpoint at exactly N prompt tokens as the conversation's pin: never thinned (quota / TTL eviction of the conversation's entry still removes it), one per conversation (a newer pin demotes the older one). N beyond the kept prefix: the prompt processing splits at N and stores the checkpoint there; N inside it: pinned only if a checkpoint at exactly N exists (RAM or disk), else a WRN; N >= the prompt length: WRN, ignored. A later branch or new chat sharing more than N tokens restores N. `GET /disk-cache` `deep_pins`. Use it for a long fixed prefix (system prompt + documents) that many chats start from | EXACT for requests without it; a pinned request gets one extra ubatch boundary at N | - |
| `--cache-disk-adopt KEY,...` | - | open other builds' cache namespaces read-only (`KEY` = the 16-hex key a build shows in `GET /disk-cache` and logs as `own key`; its directory is `ns-<KEY>`). Only a source with the same model / draft / mmproj files, per-slot context size and KV types is opened; entries are verified at load, new saves go to the own namespace, the source is never written. Use it after an upgrade that changes the key, e.g. v59 -> v60 (docs/s1/DEPLOY.md) | EXACT when the source build is exact; v60 loading pre-v60 entries: see `LLAMA_LEGACY_UNMARKED` | the previous version's key (1M profile, since v60) |
| `--spec-draft-n-max-adaptive` | off | adapt the draft length per slot from the running acceptance | output-preserving | - |
| `--spec-draft-n-max-adaptive-cost a,b[,c,d]` | built-in | depth-aware cost model for the rule above | - | - |
| `--spec-draft-n-max-adaptive-measure` | on | prefer measured round times over the cost model | - | - |
| `--backend-sampling` | off | upstream flag; on this fork it works with draft-mtp but bypasses the graph cache and the CPU fast path (slower decode) and is not bit-exact at temperature > 0, so keep it off for speed. Where the target context cannot hold a verify round (1 + n_max outputs per sequence) or under tensor split it is forced off at start (WRN `[bs-guard] --backend-sampling forced off: <reason>`; INF `[bs-guard] backend_sampling_supported=<0\|1> spec_type=<type> n_max=<N> outputs_per_seq=<M>` always) and a request with `backend_sampling: true` gets a 400; `/props` reports `backend_sampling_supported` and `speculative {type, n_max}` | LOSSY at temperature > 0 (sampling route) | off |
| `--spec-draft-policy off\|tput` | off | tput = pick the draft length that maximises committed tokens per ms (gate: no gain here) | output-preserving | off |
| `--spec-draft-n-ubatch N` (env `LLAMA_ARG_SPEC_DRAFT_N_UBATCH`) | 0 | 0250 (upstream #30459, v62 62.7): physical batch of the draft context; 0 = follow `-ub` (the default, identical to v61); a smaller N shrinks the draft's compute reserve (the second `sched_reserve … compute buffer size` of the start log; 1033.54 MiB at ub 2048 on the 1M brain) and chunks the MTP catch-up of a prefill ubatch into N-row pieces. Part of the disk-cache key today (cache_compat_measure hashes dft_ub: setting it = a new own key) | EXACT* (R110: draft identity across the catch-up width must hold - measured by the u4 unit before a compose sets it) | unset |
| `--spec-draft-sampling greedy\|probabilistic` (env `LLAMA_ARG_SPEC_DRAFT_SAMPLING`) | greedy | 0252 (upstream #27694, v63 63.5): probabilistic = at request temperature > 0, draft-simple / draft-mtp sample the draft from a draft sampler set to the request's temperature and seed (top_k 10 + temp) and the target verifies by rejection sampling (accept with min(1, p/q), else draw from norm(max(0, p - q)); grammar-aware); a T = 0 request stays greedy. Stateful samplers (mirostat v1/v2, adaptive-p) keep sample-and-match. greedy = v62 behaviour, byte-identical. Not in the disk-cache key. No startup line: the container's argv is the proof. Since v64 the composes set probabilistic (rulings R134 / R135): greedy outputs are unaffected (T = 0 bit-identical, the EXACT gate runs greedy); the off -> on decode comparison at T > 0 on the brain and the distribution check (pair gate) are scheduled (v67 / the next measurement window); the hands' 40-task coding bench holds 39/40 with it (the CPU test model's acceptance at T 0.7: 0.295 -> 0.471). `greedy` in the compose restores v63's drafting | EXACT when greedy; probabilistic = the target's output distribution by construction (rejection sampling), not the same tokens per seed | probabilistic (since v64; greedy before) |

## Sparse attention (QSA) - `LLAMA_QSA_*`, `GGML_VK_QSA_*`

| knob | default | effect | class | prod |
|---|---|---|---|---|
| `LLAMA_QSA_MIN_KV=N` | 0 | QSA layers run dense while the sequence is shorter than N | EXACT below N (dense) | 65536 |
| `LLAMA_QSA_POOLED_CACHE=1` | 0 | persistent store of the indexer's pooled block keys, re-pool only changed blocks | EXACT | 1 |
| `LLAMA_QSA_CENSUS_INC=1` | 0 | incremental block census / store plan (needs the pooled cache) | EXACT | 1 |
| `LLAMA_QSA_INPUTS_INC=1` | 0 | incremental QSA graph inputs with device-resident mirrors | EXACT | 1 |
| `LLAMA_QSA_COMPACT_BIAS=1` | 0 | selection bias from per-block tables (`GGML_OP_QSA_BIAS`), no [blocks x tokens] plane | EXACT | 1 |
| `LLAMA_QSA_GATHER_Q8=1` | 0 | gather selected K/V rows as q8_0 (type-preserving get_rows) | EXACT (?) | 1 |
| `LLAMA_QSA_GATHER_MAX_WINDOWS=N` | 0 (no cap) | cap on gather windows per ubatch | EXACT (?) | 64 |
| `LLAMA_QSA_CHUNK=C` | 0 | run a QSA layer's query half in chunks of <= C queries | EXACT (ids identical) | 128 |
| `LLAMA_QSA_CHUNK_PAD=1` | 0 | pad the last chunk | DIAG | - |
| `LLAMA_QSA_PREFILL=indexed` | scan | prefill: flash attention over the selected ids instead of a masked scan | COMPOSITION | indexed |
| `LLAMA_QSA_VIS=1` | 0 | QSA selection / indexed FA read cell metadata, no KQ mask plane | EXACT | 1 |
| `LLAMA_QSA_RELU_INPLACE=1` | 0 | in-place ReLU on the indexer score | EXACT | 1 |
| `LLAMA_QSA_POOL_REMAP=indexed\|copy` | indexed | score reads the pooled store through the remap (no copy) | EXACT | - |
| `LLAMA_QSA_HISTORY_DENSE=0\|1` | on | route a sequence dense while its indexer history is incomplete (after a restore / rewind) | EXACT for full histories | - |
| `LLAMA_QSA_HOMOGENEOUS=1` | 0 | multi-slot: homogeneous routing classes + strict envelope | COMPOSITION | - (np2 profile only) |
| `LLAMA_QSA_HOMOGENEOUS_TARGET_CAP=N` | derived | target ubatch cap for the routing classes | SCHED (?) | - |
| `LLAMA_QSA_WHOLE_BLOCKS=1` | 0 | block-level selection as in the HF reference | COMPOSITION (measured, not adopted) | - |
| `LLAMA_QSA_PATH=auto\|gather\|scan` | auto | force the attention branch | DIAG | - |
| `LLAMA_QSA_BYPASS_EXHAUSTIVE=0` | on | 0 keeps the full QSA graph when the selection already covers every key | DIAG | - |
| `LLAMA_QSA_TAIL_FIX=0` | on | 0 restores the old tail-cell bias (bug) | DIAG | - |
| `LLAMA_QSA_INDEXED_SORT=1` | 0 | sorted ids for the frozen-state tool | DIAG | - |
| `LLAMA_QSA_ROUTING_COST=1`, `LLAMA_QSA_DUMP_IDS=1\|2`, `LLAMA_QSA_CENSUS_CHECK=1`, `LLAMA_QSA_COMPACT_BIAS_CHECK=1`, `LLAMA_QSA_TAIL_ASSERT=1` | 0 | cost logging, `[qsa-ids]` dumps (since 0229 with a sha256 of the ordered id stream per layer and one `[qsa-ids-chunk]` record per selection chunk; `=2` also writes the raw ids to `LLAMA_QSA_DUMP_DIR`, optional graph range `LLAMA_QSA_DUMP_G=lo:hi`), oracle checks | DIAG | - |
| `LLAMA_QSA_DUMP_SCORE=1`, `LLAMA_QSA_DUMP_TIES=1` (+ `_TIES_K=N`, `_TIES_P=lo:hi`) | 0 | `[qsa-score]` hash of every indexer score plane (pre-bias); `[qsa-score-ties]` tied scores at the top-k boundary (patch 0229). No compute op changes, but the observed tensors become scheduler split points, so fusions across them cannot form: compare capture-on runs with capture-on runs only | DIAG | - |
| `GGML_VK_QSA_FUSED_SELECT=1` | 0 | score + block map + mask -> top-k ids in one op | EXACT | 1 |
| `GGML_VK_QSA_SCRATCH_PRESIZE=1`, `..._FA=1` | 0 | presize the selection / indexed-FA scratch at load | SCHED | 1, 1 |
| `GGML_VK_QSA_TOPK=v1\|v2` | v2 | top-k kernel (v2 = distributed radix threshold, byte-identical to v1) | EXACT | - |
| `GGML_VK_QSA_TOPK_WAVE`, `GGML_VK_QSA_TOPK_CPT` | auto | top-k subgroup size / cells per invocation | EXACT | - |
| `GGML_VK_QSA_SCORE_KREUSE=0` | on | v61, 0241: key-tile-major dispatch of the indexer score GEMM (A2b); details in "v61 package" below | EXACT | - |
| `GGML_VK_QSA_TOPK_NOKEYS=0` | on | v61, 0243: top-k select without key rows (A3); details in "v61 package" below | EXACT | - |

## MTP draft - `LLAMA_MTP_*`

| knob | default | effect | class | prod |
|---|---|---|---|---|
| `LLAMA_MTP_QSA=1` | 0 | sparse draft: the MTP block runs QSA with its own indexer | EXACT for the target (draft acceptance +0.5 pp) | 1 |
| `LLAMA_MTP_QSA_MAX_UBATCH=N` | 8 | draft catch-up ubatches above N run dense | EXACT target | - |
| `LLAMA_MTP_QSA_TOP_K=N` | model | draft selection width | changes draft only | - |
| `LLAMA_MTP_QSA_PHASE=1` | 0 | reference block phase for the draft (lost to the default on acceptance) | changes draft only | - |
| `LLAMA_MTP_CATCHUP_ATTN=0` | 1 | attention-free draft catch-up on prefill (store K/V only) | EXACT | 0 |
| `LLAMA_MTP_EHPROJ_FLAT=0`, `..._MIN_TOKENS=N` | on, 32 | MTP `eh_proj` as one flat GEMM for >= N tokens | COMPOSITION (oracle-gated) | - |
| `LLAMA_MTP_CARRIER_ZERO=1` | 0 | upstream #28333 carrier zeroing | changes draft only | - |

## Graph, memory, admission

| knob | default | effect | class | prod |
|---|---|---|---|---|
| `LLAMA_GRAPH_CACHE=K` | 0 | keep K built graphs + allocation plans, reuse on an exact match | EXACT | 8 |
| `LLAMA_GRAPH_CACHE_CHECK=1\|2\|3` | 0 | rebuild and compare on every hit (1 plan, 2 outputs, 3 stale inputs); aborts on a difference | DIAG | - |
| `LLAMA_GRAPH_CACHE_CHECK_INJECT=...` | - | fault injection for the check | DIAG | - |
| `LLAMA_GRAPH_CACHE_TRACE=1` | 0 | one `[graph-cache] ctx= n_past= n_tokens= cache= reused= inval=` line per computed ubatch (patch 0229) | DIAG | - |
| `LLAMA_KQ_VIS=1` | 0 | KQ mask from cell/token metadata, no mask plane | EXACT | 1 |
| `LLAMA_KQ_VIS_MIN_TOKENS=N` | 64 | below N tokens per batch use the classic mask plane | EXACT | 64 |
| `LLAMA_KQ_VIS_PROF=1` | 0 | `kqvis-prof:` timing lines per window of <= 64 graphs (incl. graph-cache hit/miss) | DIAG | - |
| `LLAMA_RESERVE_RUNTIME_SHAPE=1` | 0 | reserve max(worst-case, runtime) graph shape: no regrow mid-fill | SCHED | 1 |
| `GGML_ALLOC_GROW_SLACK=P` | 0 | grow compute buffers with P % slack | SCHED | 10 |
| `LLAMA_GTT_ADMISSION_MIB=N` | 0 (off) | before a prefill chunk grows GTT past N MiB, the slot waits | SCHED | GTT - 3424 |
| `LLAMA_GTT_SLOPE_B_PER_CELL`, `LLAMA_GTT_STAGING_B_PER_CELL`, `LLAMA_GTT_STAGING_STEP_MIB`, `LLAMA_GTT_ONCE_MIB`, `LLAMA_GTT_SLACK_PCT` | 18432, 2048, auto, 0, = grow slack | the admission's growth model | SCHED | 256, 0, -, 1200, 0 |
| `LLAMA_GTT_ADMISSION_MAX_WAIT_S` | 600 | then HTTP 503 | SCHED | 300 |
| `LLAMA_GTT_USED_PATH` | auto | sysfs file with GTT used bytes; use the stable `/sys/bus/pci/devices/<bdf>/mem_info_gtt_used`, never `/sys/class/drm/cardN/...` (the index can change at a reboot; [DEPLOY.md](DEPLOY.md) "GPU sysfs paths"); start log must say `headroom admission on` | SCHED | `/sys/bus/pci/devices/0000:bd:00.0/mem_info_gtt_used` |
| `LLAMA_GTT_CONCURRENT_RESERVE_MIB`, `LLAMA_GTT_HOLES_FULL_CHUNK` | 0, 0 | multi-slot admission reserve | SCHED | - |
| `LLAMA_PLE_PREFETCH=0` | on | madvise(WILLNEED) on the PLE rows of each ubatch | EXACT | - |
| `LLAMA_PLE_HOIST=1` | 0 | PLE gather as the first node (measured -3.5 % prefill) | EXACT | - |
| `LLAMA_PLE_GATHER_SORT` / `GGML_GET_ROWS_SORTED` | auto | page-ordered get_rows for large sources | EXACT | - |
| `GGML_GET_ROWS_THREADS=N` | 1 | multi-threaded gather (neutral here) | EXACT | - |
| `LLAMA_SAMPLER_FASTPATH=0\|1\|2` | 1 | candidate-window sampling fast path; 2 = verify against the full path | EXACT | - |
| `LLAMA_SPEC_TPUT_MARGIN=F` | 0.10 | margin for the tput policy | - | - |

## Vulkan backend - `GGML_VK_*`

| knob | default | effect | class | prod |
|---|---|---|---|---|
| `GGML_VK_DISABLE_MMQ_CM1=1` | 0 | turn off the int8 coopmat1 MMQ path (upstream #27952 back-port) | LOSSY when on (lowered draft acceptance here) | 1 |
| `GGML_VK_MMQ_INT8_MIN_N`, `GGML_VK_MMQ_INT8_OPS` | 0, all | where int8 MMQ applies | LOSSY | - |
| `GGML_VK_FA_GQA_TOKENS=0` | 1 | fold verify tokens x GQA heads into FA tiles; 0 = per-token dispatch | COMPOSITION | 0 |
| `GGML_VK_FREE_WAIT_IDLE=1` | 0 | wait for idle queues before freeing a >= 256 MiB buffer | SCHED | 1 |
| `GGML_VK_SUBALLOCATION_BLOCK_SIZE` | upstream | (upstream knob) 4 GiB blocks here | SCHED | 4294967296 |
| `GGML_VK_EXPERT_OCCUPANCY=1`, `..._EVERY=N` | 0, 16 | `[vk-expert-occ]` line per sampled prefill mul_mat_id: rows per expert, percentiles | DIAG (adds a barrier) | - |
| `GGML_VK_MMID_COMPACT=0` | 1 | flattened (expert, tile) grid for mul_mat_id | EXACT | - |
| `GGML_VK_DISABLE_HOIST_ROW_IDS=1` | 0 | per-workgroup ids scan instead of the hoisted table | EXACT | - |
| `GGML_VK_CONCAT_TRANSPOSE=0`, `GGML_VK_FUSE_HC_COMBINE=0`, `GGML_VK_FUSE_SIGMOID_MUL=0`, `GGML_VK_FUSE_GDN_PRE=0` | on | disable one fork kernel / fusion (A/B) | EXACT | - |
| `GGML_VK_FA_DEADV_LDS=1`, `GGML_VK_FA_NO_ZERO_DEAD_V=1` | 0 | FA dead-column variants (A/B; the second reopens an RDNA3 signed-zero hazard) | DIAG | - |
| `GGML_VK_OPT_WINDOW=N` | 20 | graph_optimize independence window | COMPOSITION | - |
| `GGML_VK_DMMV_RM_{KQ,STDQ,KQ_INT,STDQ_INT,F32}` | built-in | rows per workgroup for dense mat-vec | EXACT | - |
| `GGML_VK_ASYNC_READ_UMA=1`, `GGML_VK_ASYNC_READ_COPYBUF=1`, `GGML_VK_FLOPS_SEED_LEGACY=1`, `GGML_VK_DISABLE_DESCRIPTOR_REUSE=1` | 0 | readback / submit / descriptor variants (A/B) | EXACT | - |
| `GGML_VK_DISABLE_FUSION_PATTERNS=a,b`, `GGML_VK_FUSION_LIST=1`, `GGML_VK_FUSION_COUNT=1`, `GGML_VK_FUSION_DIAG=1`, `GGML_VK_SUBMIT_LOG=1` | - | fusion / submit diagnostics | DIAG | - |
| `GGML_VK_BUF_LOG=1` | 0 | 0244 (v62 62.1, `[TAG_VK_BUF_LOG]`): one INFO line per Vulkan buffer allocation, `[vk-buf] <device> kind=device\|host\|other size=<B> (<MiB>) type=<memory type index> heap=<heap> flags=<VkMemoryPropertyFlags> wc=<0\|1> import=<0\|1>`; kind device = `ggml_vk_create_buffer_device` (weights, KV / recurrent / pool buffers, preallocs), host = pinned host memory, other = staging / aux; wc=1 = host-visible without HOST_CACHED (write-combined for CPU reads). Prints only (the #30049 read-path change is parked, R129) | DIAG | - |
| `GGML_SCHED_PROFILE=1`, `GGML_GET_ROWS_STATS=1\|2` | 0 | host-side scheduler timers, get_rows census | DIAG | - |

## Added after patch 0265 (in v73)

Defaults below are read from the v73 code. The package sections that follow name the patches that added each older knob;
their defaults are the same in v73. The v75 rows (`--drift-guard`, `--chat-template-file`) are read from the v75 code, the v76 / v77 rows (`GGML_VK_SYNC_READ_CHUNK_MIB`, `--cache-align-bytes`, the tool flags) from the v77 code. Their patch rows are in docs/s1/PATCHES.md (0266-0505); the tag in the code comment
is the provenance.

| knob | default | effect | class | prod |
|---|---|---|---|---|
| `--cache-disk-async N` (env `LLAMA_ARG_CACHE_DISK_ASYNC`) | 0 | `[TAG_DISK_ASYNC_SAVE]`: asynchronous disk-cache save with N MiB of host staging; the server loop only copies the slot state off the device, worker threads hash the 4 MiB blocks and write the new ones; a save waits only when N MiB are not written yet; 0 = synchronous. Not in the disk-cache key | SCHED | 1024 |
| `--cache-disk-incr` (env `LLAMA_ARG_CACHE_DISK_INCR`) | off | incremental asynchronous save (needs `--cache-disk-async`): KV blocks whose cells were not modified since the slot's last committed save are taken from that save instead of the device; the files are byte-identical to a full copy. Not in the disk-cache key | EXACT (same file bytes) | on |
| `LLAMA_SPEC_OVERLAP=0\|1\|2` | 0 | `[TAG_T2_HOST_SPLIT]` / `[TAG_T2_SEQ_RM_COUNTED]`: 1 = trimmed host phase of each speculative round (counted top-down `seq_rm`, no per-round prompt copy for an MTP-only drafter); 2 = T2 step 2 (0419, code only, not in my composes), log `LLAMA_SPEC_OVERLAP=N: T2 step N on`; setting the variable at all also prints the per-phase host split next to the round time line. Not in the disk-cache key | EXACT (=1; output bytes unchanged); =2 not gated | 1 |
| `GGML_VK_QSA_TOPK_ONEPASS=0\|1` | on on gfx1151, off elsewhere | `[TAG_QSA_TOPK_ONEPASS]` (0275): the QSA top-k cell form as sample -> one filter pass -> exact select of the candidates, v2 per row where the candidates do not fit; gated per dispatch by `GGML_VK_QSA_TOPK_ONEPASS_MIN_KV` / `_MIN_CELLS`. Startup line `qsa_topk: onepass on\|off (...)` | EXACT (v2's ids and order) | - |
| `GGML_VK_QSA_TOPK_V3=0\|1` | on on gfx1151, off elsewhere | `[TAG_QSA_TOPK_V3]` (0361): the single-pass selection over blocks (a block = one key weighted by its cells visible to the row); needs onepass, the nokeys form and subgroup shuffle. Startup line `qsa_topk: v3 on\|off (...)` | EXACT (v2's ids and order) | - |
| `GGML_VK_QSA_TOPK_V3_MIN_ROWS=N` | 2 | v3 only for selections of >= N rows; fewer rows (a decode row) use onepass. Path only | EXACT | - |
| `GGML_VK_QSA_BIAS_FOLD=0\|1` | 1 | `[TAG_QSA_BIAS_FOLD]`: the QSA block bias is computed in the epilogue of the QSA score instead of a separate `[n_blocks, np, n_stream]` node. Startup line `qsa_bias_fold: on\|off (...)` | EXACT (v71 package gate) | - |
| `LLAMA_GDN_REPLAY=0\|1` | on when every recurrent layer is on a gfx1151 Vulkan device, off elsewhere | `[TAG_GDN_REPLAY]`: the Gated-DeltaNet state after a speculative verify is committed by replaying the accepted tokens instead of keeping a state plane per draft position. Startup line `gdn_replay: on\|off (<reason>)`. Not in the disk-cache key | EXACT (state bytes and outputs equal to the planes path) | - |
| `LLAMA_GDN_SNAPSHOT_MARGIN_MIB=N` | 512 | `[TAG_GDN_REPLAY]`: margin of the GDN snapshot admission (per-heap free value clamped at 0; on UMA the largest heap). Not in the disk-cache key | SCHED | - |
| `GGML_VK_HC_TAIL_FUSE=0\|1` | 1 (needs the push-constant room) | `[TAG_HC_TAIL_FUSE]` (0412-0414): the qwen4exp hc_mix tail (SIGMOID_MUL + MULTI_ADD_SCALE) in one dispatch `hc_tail_mix`; a dst that overlaps a source falls back (`overlap:hc_tail_mix` in `GGML_VK_FUSION_COUNT`). Startup line `hc_tail_fuse: on\|off (GGML_VK_HC_TAIL_FUSE, default on)`. Not in the disk-cache key | EXACT (hc_mixed bytes) | - |
| `GGML_VK_ADD_RMS_ROWS=0\|1` | 1 (under `GGML_VK_FUSE_HC_COMBINE`) | `[TAG_ADD_RMS_ROWS]` (0415-0417): HC_COMBINE + the next RMS_NORM_MUL (hc_norm) in one dispatch `hc_combine_rms`, any row count; =0 the v70 pair. Startup line `add_rms_rows: on\|off (GGML_VK_ADD_RMS_ROWS, default on)`. Not in the disk-cache key | EXACT (HC_COMBINE_RMS_EXACT, e2e hashes) | - |
| `LLAMA_QWEN4EXP_MERGE_PLAN=0\|1` | on on gfx1151, off elsewhere | `[TAG_MM_PLAN]` (0409-0411): above `LLAMA_QWEN4EXP_MERGE_MAX_N` hc_inject still merges into hc_down where the Vulkan dispatch plan says the merged rows are bit-identical. Startup line `qwen4exp merge plan: on\|off (...)` + one line per n. Not in the disk-cache key | EXACT (K-proof per device) | - |
| `GGML_VK_PREWARM_SHAPES=0\|N` | on | `[TAG_VK_PREWARM_SHAPES]` (0420): the first graph calls compile the other decode-width / prefill-tile pipelines (lazy compiles 159 -> 68 on s1). Startup line `prewarm_shapes: on\|off (...)`. Not in the disk-cache key | SCHED | - |
| `LLAMA_QSA_IDX_F16_DECODE=0\|1` | 0 | `[TAG_QSA_IDX_F16_DECODE]` (0421-0424): where QSA_SCORE is refused (1-2 query rows: decode, MTP draft) the indexer score reads the f16 mirror via MUL_MAT_ROWS F16 store. Startup line `qsa_idx_f16_decode: on\|off (...)`. In the disk-cache key | LOSSY/class B when 1 | - |
| `GGML_VK_DECODE_FUSE=0\|1` | on | `[TAG_DECODE_FUSE]` (0444-0453, 0457): the D3 decode fusions `shexp_tail`, `shexp_glu_sig`, `gdn_qk_gate` at <= 32 rows (tokens x sequences); =0 = the v72 dispatches. Startup line `decode_fuse: on\|off (GGML_VK_DECODE_FUSE, default on)`. Exact-listed in CACHE_ENV_EXACT (not in the disk-cache key) | EXACT | - |
| CMake `GGML_VULKAN_DECODE_FUSE_MUTANT=0\|11\|21\|31\|32` | 0 | (0451, 0454): tests only - a mutant build of one D3 fusion whose DECODE_FUSE_EXACT cases must FAIL; WARN `decode_fuse: MUTANT BUILD <m> ...` | DIAG | - |
| `--drift-guard off\|stop` (env `LLAMA_ARG_DRIFT_GUARD`) | off | (0479-0483, v75): `stop` ends a reply when the model generates the template's think-close special token (`</think>`) again in the content phase; the token is not emitted, the reply ends with `finish_reason` stop and `stop_type` `think_reenter`; a speculative draft past the trigger is trimmed and the MTP carry re-picked. Per-request `"drift_guard": true\|false`. Arms only when the end tag is one special token; startup line `drift guard: inactive (template): <why>` otherwise. Not in the disk-cache key | EXACT when untriggered (sampled ids unchanged) | off |
| `--chat-template-file FILE` (upstream flag) | GGUF template | (0475/0476/0478, v75): the composes pass `models/templates/qwen3.8-flash-next-preserve-ws.jinja` (brain) or `qwen3.8-flash-next-gsq-preserve-ws.jinja` (hands), the GGUF template with the reasoning/content boundary kept as generated; byte-identical to the GGUF template for trimmed or empty reasoning. Needs `--jinja` before it. Not in the disk-cache key (0478) | prompt rendering changes by design for untrimmed reasoning | preserve-ws template |
| `GGML_VK_SYNC_READ_CHUNK_MIB=N` | 64 | `[TAG_VK_READ_CHUNK]` (0487-0488, v76): a synchronous staged device read larger than N MiB streams through a two-slot ring (2 x N/2 MiB) in the device's sync staging buffer instead of growing that buffer to the whole read (a 1M slot save used to keep about 545 MiB of staging GTT); `0` = whole-read staging (v75). Startup line `sync_read_staging: chunked, N MiB ring (...)` or `whole read (GGML_VK_SYNC_READ_CHUNK_MIB=0)`. Exact-listed in CACHE_ENV_EXACT (0495, not in the disk-cache key) | EXACT | - |
| `--cache-align-bytes on\|off` (env `LLAMA_ARG_CACHE_ALIGN_BYTES`) | off | (0489-0494, v76): byte-aligned prompt-cache matching - a text prompt that repeats a cached reply with another (canonical) token segmentation of the same bytes keeps the cached ids up to the last joint token boundary before a special token, instead of re-processing from the first re-segmented token. Fingerprint-neutral. Not in my composes | outputs can differ on the re-segmented spans (KV math unchanged) | - |
| `--tools-runtime ssh:<user>@<host>` (upstream flag, env `LLAMA_ARG_TOOLS_RUNTIME`) | none (host) | upstream #26774: the webui built-in tools (`--tools`) run on a remote POSIX host over ssh (key auth, trusted host key); also `docker:<image>`, `podman:<image>`, `docker-container:<id>`. For SSH mode the runtime needs an SSH client. My private brain runs `--tools all --tools-runtime ssh:<a dedicated user>@<the host>`; the public composes enable no tools | SCHED (tools only) | - |
| `--tools-read-max BYTES` | 262144 | (0496, 0499, v77): largest file `read_file` returns whole; larger files must be read by line range; min 4096 | tools only | - |
| `--tools-exec-timeout SEC` / `--tools-exec-timeout-max SEC` | 60 / 600 | (0497, 0499-0501, v77): `exec_shell_command` timeout when the model gives none / the clamp for a requested one; a timeout kills the process group and returns exit code 124 with `[exit due to timed out]`. Startup refuses max < default | tools only | - |
| `--tools-exec-output BYTES` / `--tools-exec-output-max BYTES` | 65536 / 262144 | (0497, 0499, v77): `exec_shell_command` output cap when the model gives none / the clamp for a requested `max_output_size`. No env aliases (the tool limits never reach the disk-cache fingerprint) | tools only | - |

## v64 package - patches 0262, 0263, 0265

All three are in v64 and none is set in my composes: the "default" column is what v64 runs. On by default, EXACT as part of the
gated package (the short tier of the oracle by ruling, bit-identical logits, states and ordered selected ids against the v59
reference on the candidate passes; each kernel's byte classifier identical to the v63 build; its release gate record, not in this tree).
The `=0` switches exist for A/B runs and to bisect. The two tile levers print one WARN line per device (shown in the effect
column); the flash-attention layouts print nothing. All three are host-side choices for AMD coopmat1 (not coopmat2); other
devices keep their pipelines and stay silent.

| knob | default | effect | class | prod |
|---|---|---|---|---|
| `GGML_VK_MMID_TILE_G2A=0` | on | 0262 (G2a): where the 0232 BM 128 x BN 64 mul_mat_id tile applies (AMD coopmat1, q4_K / q5_0 / q8_0 / q6_K / iq3_s experts, m > 64 and n > 64), it runs 8 warps of WM 64 x WN 16 (was 4 warps of WM 64 x WN 32, LDS pad 4) in a 512-invocation workgroup; same fragments, same K loop, same bits. Needs requiredSubgroupSize 64 (subgroup size control, >= 8 subgroups per workgroup) and 512-invocation workgroups, else the 0232 tile stays. Pipelines `*_l_g2a` / `*_aligned_l_g2a`. Startup line once per device, on AMD coopmat1 devices only: `mmid_tile_g2a: on (... LDS pad 2 = 72 B stride (default on RADV; not 16-B aligned, RADV only) ... subgroup 64 pinned ...)`, `mmid_tile_g2a: off (<reason>; the B1 tile stays)` (knob 0 / tile shape / WARP != 64 / no subgroup-64 pin / < 8 subgroups per workgroup / workgroup limits < 512 / non-conformant pad off RADV) or `off (GGML_VK_MMID_TILE_BM128=0 \| AMD proprietary driver; the upstream mul_mat_id tiles stay)`. `=0` = the 0232 tile. 780M kernel test n 2048: q4_K / q5_0 / q8_0 -17 / -15 / -12 %, iq3_s / q6_K -17 / -14 %; s1 MUL_MAT_ID node -4.1 % at 32k | EXACT | - |
| `GGML_VK_MMID_TILE_G2A_PAD=N` | 2 on RADV, else 4 | 0262: the G2A LDS row pad, 0 / 2 / 4 / 6 / 8 (parsed with strtol; other values ignored with a warning). Pad 2 = a 72-byte stride is the measured lever (780M n 2048: -10 ... -19 %; pad 4 = 80 B: -3 ... +2 % vs the 0232 tile) but violates VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986 (16-byte stride alignment): RADV-only by design (conflict-free and bit-identical there); a non-conformant value off RADV turns G2A off. A `GGML_VULKAN_VALIDATE` build defaults to 4, so validation builds run the conformant layout while RADV production runs pad 2 (the production evidence is the gate on the real image); with a loader-enabled validation layer on a normal build (`VK_INSTANCE_LAYERS`, vkconfig) set `GGML_VK_MMID_TILE_G2A_PAD=4`. The startup line shows the pad, the stride in bytes and whether it is 16-B aligned | EXACT (the bits do not depend on the pad; pad 4 27/27 classifier-identical) | - |
| `GGML_VK_FA_SFPV_ALIAS=0` | on | 0263 (FA1): in the coopmat1 flash-attention kernel the P.V staging buffer lives in the storage of the softmax staging; their lifetimes are disjoint, so nothing is shared at the same time; -4 KiB of LDS per workgroup. Dense multi-row dispatches only (no selected-ids / indexed QSA path, no GQA-token fold): the decode, verify and indexed pipelines are byte-identical with or without it; the shared-memory estimate keeps the old sizes, so no pipeline verdict changes. No startup line: the knob's absence from the environment (or `=1`) is the proof | EXACT | - |
| `GGML_VK_FA_V_CHUNK=0` | on | 0263 (FA1): the dead-column V tile is staged per 16-row chunk instead of whole (the V staging 8 -> 2 KiB on aligned f16); aligned dispatches only, the same dense multi-row rule as above. Together the two layouts take the head-size-256 kernel from 31 to 21 KiB of LDS and from 4 to 6 workgroups per WGP on RDNA3. Test `tests/test-fa-prefill-exact` (hashes equal to the pristine build on 44 cases: n_kv 8k / 32k / 64k, q8_0 / f16, visibility / plane masks, unaligned, odd row counts, decode folds). 780M interleaved A/B, q8_0 K/V, nb 2048: 8k / 32k / 64k -12.8 / -18.0 / -16.5 %; s1 FLASH_ATTN_EXT node -16.5 % at 32k | EXACT | - |
| `GGML_VK_DENSE_TILE_G1=0` | on (the table) | 0265 (G1): where the base plan picks the AMD coopmat1 l tile with split_k 1 for a dense q4_K / q5_0 / q6_K x f32 matmul with n >= 512, three rules choose a 2-warp tile: q4_K / q6_K m >= 2048 k >= 2560 -> BM 64 x BN 128 (2 warps of 64 x 64), q5_0 m >= 2048 k <= 640 -> BM 128 x BN 64; LDS pad 4 (a 16-B aligned stride, conformant), requiredSubgroupSize 64 pinned, 128 threads; other shapes (the hc 320 x 10240 matmuls, m <= 16, split_k > 1, n < 512) keep their tiles; pipelines `*_g1`. `=0` = the base tiles. `=BLOCK:BM:BN:WM:WN:PAD` = one sweep tile for every eligible shape (A/B only; a pad that is not a multiple of 4 is RADV-only; an invalid tile is refused with a warning and the base tile kept). Startup line once per device, always: `dense_tile_g1: table on (3 rules) (q4_K / q6_K m >= 2048 k >= 2560 -> BM 64 x BN 128, q5_0 ... -> BM 128 x BN 64, 128 threads, LDS pad 4 / 4, subgroup 64 pinned, pipelines *_g1; GGML_VK_DENSE_TILE_G1)`, `dense_tile_g1: sweep tile ...` or `dense_tile_g1: off (<reason>; the base dense tiles stay)` (knob 0 / not AMD coopmat1 / proprietary driver / no subgroup-64 pin / base tile without 16 x 16 fragments). 780M kernel test: the large q4_K shapes -31 ... -38 %, q6_K 10240 x 2560 -24 %, q5_0 10240 x 320 -12 %; on s1 the G1-eligible nodes net -4.1 % at 32k with a mixed per-shape picture (its release gate record, not in this tree), so the table may be re-cut for gfx1151 | EXACT | - |

## v63 package - patches 0252-0259

In v63, nothing new is set in my composes: the "default" column is what v63 runs. The package gate (full S0.1 oracle,
its release gate record, not in this tree) is EXACT against the v59 reference. 0253 / 0254 (MUL_MAT_ID: skip the B columns of a tile
that are not rows of the expert, and read the tile list written by the expert-count prepass) have no runtime knob; the
existing `GGML_VK_MMID_COMPACT=0` and `GGML_VK_DISABLE_HOIST_ROW_IDS=1` keep their meaning, and the build option below is
test-only. 0257 / 0258 (context checkpoints and the MTP draft state in the `/slots` save file) and 0259 (a checkpoint restored
from a slot file never enters the disk cache's deep store or becomes a pin) have no knob either. The server flags and the
request field are in the first table: `--spec-draft-sampling` (0252), `--cache-disk-ckpt-semantic` (0255), `cache_pin` (0256).

| knob | default | effect | class | prod |
|---|---|---|---|---|
| CMake `-DGGML_VULKAN_MMID_SKIP_NEGCTL=ON` | OFF | 0253, tests only: a negative-control build in which the MUL_MAT_ID skip counts one row too few in every matmul_id variant (the last real row of each expert's last partial tile is dropped), so the gate can prove its test catches a broken skip; the library logs `NEGATIVE-CONTROL BUILD` and must never ship | DIAG (deliberately wrong) | OFF |

## v61 package - patches 0241-0243

Both are in v61 and neither is set in my composes: the "default" column is what v61 runs. On by default, EXACT as part of the
gated package (bit-identical logits, states and ordered selected ids against the v59 reference on my oracle, and each lever's
off arm equal to the same reference; its release gate record, not in this tree). The `=0` switches exist for A/B runs and to bisect.
Each prints one startup line (shown in the effect column). 0242 has no knob.

| knob | default | effect | class | prod |
|---|---|---|---|---|
| `GGML_VK_QSA_SCORE_KREUSE=0` | on | 0241 (A2b): a QSA_SCORE plane of >= 2 N tiles (a prefill chunk: 128 queries x 4 heads = 4 N tiles) runs on the `*_qsa_kr` twin of the pipeline v60 picks, with the workgroups numbered key tile major, so the workgroups reading one tile of pooled keys are dispatched back to back. Each workgroup runs the same per-tile program, so the bits do not change. Needs coopmat1 (not coopmat2) and split_k 1; one-N-tile planes (decode / verify widths) keep the v60 dispatch. `=0`: the v60 dispatch order, the kr pipelines are not created. Startup line `qsa_score_kreuse: on\|off (...; max <n> workgroups)` | EXACT | - |
| `GGML_VK_QSA_SCORE_KREUSE_MAX_WG=N` | unset (device limit) | 0241: a plane whose workgroup count exceeds `maxComputeWorkGroupCount[0]` falls back to the v60 dispatch; this test hook lowers that limit (only values below the device's are taken) so the fallback can be exercised on a real device | EXACT (the gate ran it at 4) | - |
| `GGML_VK_QSA_TOPK_NOKEYS=0` | on (with the v2 select) | 0243 (A3): the cell form of the QSA top-k select (`topk_radix_select_v2_vis_nk`) computes each cell's key from the score bits and the visibility with integer instructions instead of storing and re-loading per-cell key rows; the scratch has no key region (a 524k test: 258 -> 32.25 MiB preallocated). Equal to the keyed path for finite / -inf, non-subnormal scores. The block form and v1 are unchanged. `=0`: the v60 keyed path. Startup line `qsa_topk: v2 ...; nokeys on\|off` | EXACT | - |
| `GGML_VK_QSA_TOPK_NOKEYS_CHECK=1` | off | 0243, debug: flags visible scores outside the domain where the integer key equals the keyed one (subnormal / NaN / +inf) in a host-visible word and logs one WARN at synchronize; it does not change the selection | DIAG | - |

## v60 package - patches 0227-0240

All of these are in v60 and none is set in my composes: the "default" column is what v60 runs. Every compute change below
that is on by default is EXACT as part of the gated package (bit-identical logits, states and ordered selected ids against v59
on my oracle, see its release gate record, not in this tree); the `=0` switches exist for A/B runs and to bisect. The B2 tile (0233) is off
and was not in the gated configuration. Patch numbers: docs/s1/PATCHES.md.

**On by default in v60:** `GGML_VK_FUSE_MULTI_ADD_SCALE`, `GGML_VK_FUSE_SCALE_SILU` (0227), `GGML_VK_FUSE_CONCAT_SSM_CONV` (0228),
`GGML_VK_MMID_PRECAST_B` (0231), `GGML_VK_MMID_TILE_BM128` (0232), `GGML_VK_DENSE_TILE_M16` (0234), `GGML_VK_QSA_SCORE_EPILOGUE`
(0235), `GGML_VK_MMVQ_HOIST` from 2 columns (0236), `LLAMA_KQ_VIS_MIRROR` (0237, only with `LLAMA_KQ_VIS=1`),
`LLAMA_QSA_POOLED_F16_MIRROR` (0240, only with the score epilogue on), `LLAMA_LEGACY_UNMARKED=1` (0239).
**Off by default in v60:** `GGML_VK_DENSE_TILE_B2`, `GGML_VK_DENSE_TILE_B2_XL` (0233, slower on gfx1151), and every debug knob:
`GGML_VK_DISPATCH_LOG` (0230), `LLAMA_SPEC_TRACE_IDS` (0238), `LLAMA_QSA_DUMP_*` / `LLAMA_GRAPH_CACHE_TRACE` (0229), the
`_CHECK` modes of 0237 and 0240.

| knob | default | effect | class | prod |
|---|---|---|---|---|
| `GGML_VK_FUSE_MULTI_ADD_SCALE=0`, `GGML_VK_FUSE_SCALE_SILU=0` | on, on | 0227: a multi_add followed by a SCALE runs as one dispatch (qwen4exp hc_mix stream mean and the QSA pooled-key mean), SCALE + SILU after the hc w_down projection runs as one; pattern names `multi_add_scale`, `scale_silu` for `GGML_VK_DISABLE_FUSION_PATTERNS`; the node order is v59's with the knobs on or off | EXACT | - |
| `GGML_VK_FUSE_CONCAT_SSM_CONV=0` | on | 0228: the GDN conv reads its window from the conv state and x instead of a written concat (prefill ubatches only; patterns `concat_ssm_conv`, `_silu`, `_bias_silu`); `=0` also restores the v59 graph_optimize order | EXACT | - |
| `GGML_VK_MMID_PRECAST_B=0` | on | 0231: AMD coopmat1 mul_mat_id converts B to f16 once (shared by gate and up) and runs the f16-B twin of the shader, instead of converting in every tile; q4_K / q5_0 / q8_0 / q6_K / iq3_s experts only | EXACT | - |
| `GGML_VK_MMID_TILE_BM128=0` | on | 0232: AMD coopmat1 mul_mat_id uses a BM 128 x BN 64 tile when m > 64 and n > 64 (upstream keeps the large tile off on AMD); same types as above | EXACT | - |
| `GGML_VK_DENSE_TILE_M16=0` | on | 0234: AMD coopmat1 dense matmul with m <= 16 (the qwen4exp hc inject, m = 4) on a BM 16 x BN 16 tile instead of the s tile; q4_K / q8_0 A, split_k 1 | EXACT | - |
| `GGML_VK_DENSE_TILE_B2=1`, `GGML_VK_DENSE_TILE_B2_XL=1` | off, off | 0233: AMD coopmat1 dense tile plan for q4_K / q5_0 / q6_K with m <= 384 on BM 64 x BN 128 (split_k 1 only); `_XL=1` also m >= 2048 on BM 128 x BN 256. Off because the hc tile is 2.6x slower on gfx1151 for q4_K 320 x 10240 (137.5 -> 356.4 ms per 2048-token ubatch); A/B only | op tests bit-identical; not covered by the package gate | - |
| `GGML_VK_QSA_SCORE_EPILOGUE=0` | on | 0235: the QSA indexer score is one node (`GGML_OP_QSA_SCORE`): ReLU, the ordered 4-head sum and the block bias happen in the coopmat1 store of the score GEMM, no per-head plane. Decode / 2-token verify and non-coopmat1 backends keep the op chain; `=0` = the v59 graph node for node | EXACT | - |
| `LLAMA_QSA_POOLED_F16_MIRROR=0`, `LLAMA_QSA_POOLED_F16_MIRROR_CHECK=1` | on, off | 0240: an f16 mirror of the QSA pooled-key store, written in the same graph as the f32 rows; the indexer score GEMM at 3+ rows (prefill chunks, verify rounds) reads it instead of converting the f32 keys (half the bytes, the same f16 values). 1-2 rows and the CPU keep the f32 store. Costs half the f32 store: about 0.8 GiB at 1M (measured +779 MiB). Off as well when the score epilogue is off. `_CHECK=1` compares every mirror row with its f32 row after each graph and aborts on a difference (debug) | EXACT | - |
| `GGML_VK_MMVQ_HOIST=0`, `GGML_VK_MMVQ_HOIST_MIN_COLS=N` | on, 2 | 0236: mat-vec at 2..8 columns (the speculative verify widths): the MMVQ q4_0 / q5_0 / q8_0 / q4_K and the f32 x f32 kernels unpack A once per row instead of once per column, from N columns on (0 = off, > 8 = 8). Startup line `mmvq_hoist: on from N columns` | EXACT | - |
| `LLAMA_KQ_VIS_MIRROR=0`, `LLAMA_KQ_VIS_MIRROR_MAX_TOKENS=N`, `LLAMA_KQ_VIS_MIRROR_CHECK=1` | on, 16, off | 0237, with `LLAMA_KQ_VIS=1`: the KQ visibility planes of a single-stream cache live in a device mirror updated with the changed cells only; ubatches of <= N tokens read it instead of a per-graph upload (at 1M that upload was 16.6 MiB per round). `_CHECK=1` reads it back and aborts on any difference from a fresh fill. Startup line `kq_vis_mirror = on` | EXACT | - |
| `LLAMA_LEGACY_UNMARKED=0\|1` | 1 | 0239: how v60 treats state written by v59 and older ("unmarked": no `IXY1` mark). 1 = a disk-cache entry or a context checkpoint is loaded only when its stored token stream has no image, and its cells pass the intact-text-history check; image entries are refused (a cache miss). 0 = strict: no unmarked state is ever loaded. A raw `/slots` restore of an unmarked file is refused either way. Shown in the disk-cache startup line (`legacy unmarked states: ...`) and in `GET /disk-cache` (`legacy_unmarked`) | EXACT (cache policy, no key change) | - (= 1) |
| `GGML_VK_DISPATCH_LOG=1` | 0 | 0230: one `[vk-dispatch]` line per MUL_MAT / MUL_MAT_ID / MUL_MAT_ROWS dispatch decision: path, types, m / n / k, n_as / n_used, pipeline, split_k, mmvq / mmq; no barrier | DIAG | - |
| `LLAMA_SPEC_TRACE_IDS=1` | 0 | 0238: one `[spec-ids]` line per speculative verify round: round, n_past, the drafted ids, width, the accepted ids, draft / catch-up / verify wall time, n_att (draft positions sampled). For comparing draft proposals between two builds | DIAG | - |

## RAD1 Vision

| Option | Effect |
| --- | --- |
| `mm-max-patches` | Base v85 profiles use 0. The S1 Qwen4 [Vision build](../../tools/rad1-direct/vision/README.md) sets 16384. |

## RAD1 RDNA

| Option | Effect |
| --- | --- |
| `build-rdna.sh ROCM_PATH OUT ARCH` | [Build HIP kernels](../../vendor/radiance-rdna/README.md) for an explicit target of gfx1150, gfx1151, gfx1152, gfx1200 or gfx1201. |

## Test / debug only

`LLAMA_GDN_NO_DIRECT`, `LLAMA_SERVER_DEBUG_FAULT=slot|decode|ckpt`, `LLAMA_PLE_DUMP=<file>`, `LLAMA_KLD_DUMP=<file>`
(llama-perplexity), `GGML_TEST_*` (test-backend-ops).

## RAD1 KV preallocation

`[TAG_RAD1_KV_PREALLOC]` · 0639 · opt-in scheduling experiment

The [v88 launcher](../../deploy/image/serve) accepts
`qwen4 [--check] [--kv-prealloc on|off] [--slots 1|2|3]`. The default is off. The launcher
selects a complete model YAML before it starts the server. In a custom
configuration, set `kv-prealloc: on` under `models.qwen4`. Keep the rebuilt
server, driver and plugins together. The original v85/v86 text executables
do not implement this setting.

The new mode reserves the KV address range, backs an initial 8,192
token positions and adds backing in chunks before demand reaches the
mapped boundary. Growth requires headroom on both the GPU and host.
An idle trim keeps active cache pages. If the headroom check denies
growth, the scheduler uses the mapped capacity and may evict prefixes or
reject a request. A device or mapping error can stop the engine.
At the full configured window the physical peak
can reach the static allocation. Turning this on leaves the configured
slot count and the token limit unchanged.

Use one dedicated Qwen4 model on unified gfx1151 with the AQL backend,
TP1, all_vram, i8 KV, 1,048,576 configured positions, 1–3 slots, a 2,048
token batch, fixed coupled MTP2 and nearest prefix resume with two
checkpoints at 1,024-token intervals. The packaged default has two slots
and one request in flight. Only an explicit `--slots N` sets both counts
to N. The corresponding files are named `qwen4-N.yaml` and
`qwen4-N-prealloc.yaml` under `/opt/rad1/vision`.
Shared or tiered pools and unsupported devices are outside this mode.
The [host regression](../../tools/rad1-direct/test-kv-prealloc.sh) checks
allocation, scheduler decisions and rollback using synthetic tokens.
It cannot establish numerical equivalence or speed at the full window.

## Web UI context checks

`[TAG_WEBUI_BUDGET]` · 0640 · client policy

The Web UI estimates the pending request against the known context window.
After a summary it checks the new conversation again before sending.
When a request still exceeds the estimate, shorten it and retry manually.
An unknown window or a later server-side template change can invalidate
the estimate. This check applies to the interactive chat send flow.

## v88

`[TAG_RAD1_V88]` · 0641 · packaging

`LLAMA_ARG_STATIC_PATH=/opt/s1-ui-v88` selects the bundled Web UI in
the GGUF server. Keep the existing server entrypoint and use `--path`
for your own assets. [Qwen4 Vision](../../deploy/rad1/README.md#qwen4-vision)
and the other five RAD1 models use `/opt/rad1/serve` on gfx1151.
Use `/opt/rad1/text/serve` to keep the previous text runtime.
