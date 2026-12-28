# Packed post-RoPE rows on Vulkan

The standalone test checks conversion, scoring, selection and selective decoding
against the scalar [CPU reference](KV_CPU.md). It requires no weights. The optional
[GGML test](#optional-ggml-graph-test-on-lavapipe) adds graph execution.
Both use generated data only. The physical graph test requires a separate
[RADV build](#optional-ggml-graph-test-on-radv).

## Reproduce

Run from the root of this source tree. The first command needs a C++17 compiler.
The CPU test compares the shared scalar shader functions to `src/llama-dsv41-cpu.h`
for all 32,640 nonnegative finite BF16 magnitude patterns, both scale formats,
signed codes, rounding boundaries and invalid scales. It builds deterministic
inputs and expectations for the four shapes. It does not execute SPIR-V.

```bash
set -euo pipefail
out=$(mktemp -d)
flags=(-std=c++17 -O1 -fno-fast-math -ffp-contract=off -Isrc)
c++ "${flags[@]}" tests/s1/test-dsv41-kv-vulkan.cpp -o "$out/math"
"$out/math" --cpu
```

Continue in the same shell in an isolated Linux environment with only the Mesa
Lavapipe ICD, no hardware device nodes, Vulkan 1.2 headers, the loader and
`glslc`. Both binaries require little-endian IEEE F32.

```bash
ops=(pack score gather topk)
for i in "${!ops[@]}"; do
    glslc -Werror --target-env=vulkan1.1 -fshader-stage=compute -Itests/s1 \
        -DOP="$i" tests/s1/dsv41-kv.comp -o "$out/${ops[i]}.spv"
done
c++ "${flags[@]}" -DDSV41_KV_TEST_LAVAPIPE tests/s1/test-dsv41-kv-vulkan.cpp -o "$out/kv" -lvulkan
(cd "$out" && env -i PATH=/usr/bin:/bin HOME="$out" LP_NUM_THREADS=1 \
    VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json ./kv --lavapipe)
```

### Compiler definitions

The CMake switches and test commands are unchanged. For standalone builds, use one mode
per executable. Earlier names remain available as aliases. Mixed spellings of a single
definition must have the same value.

| Purpose | Current definition | Older definition |
| --- | --- | --- |
| Standalone lavapipe | `DSV41_KV_TEST_LAVAPIPE` | `S1_LVP` |
| Standalone RADV | `DSV41_KV_TEST_RADV=1` | `S1_DSV41_KV_RADV=1` |
| GGML graph runner | `DSV41_KV_TEST_GRAPH` | `S1_KV_GGML` |
| RADV graph extension | `DSV41_KV_TEST_GRAPH_RADV=1` | `S1_KV_GGML_RADV=1` |

Use the RADV graph extension on the Vulkan library and its RADV graph runner together.
The runner also requires the graph definition. The separate lavapipe runner uses only
the graph definition.

## Layout and checks

Each case uses 13 keys, two tokens, 32 index heads of width 128, four picks per
token and either zero or three extra 32-bit words per stride. The test uses 32
index heads for **both** D64 and D512. The 44-byte push block contains dimensions
and strides in words. Four descriptor ranges cover F32 input, packed data,
mask/weight/ID metadata and status/scores/gathered values. Each range has guards.

* Pack consumes already transformed F32 values. Each key uses 36 NVFP4 bytes per
  64 elements followed by 68 MXFP4 bytes for its index. Each index query uses
  68 MXFP4 bytes. Compact combined key rows are 104 and 356 bytes. The kernel
  rounds to BF16 and constructs each scale and value code using exact thresholds.
* Score reads the packed index and query directly. It computes
  `sum_h(max(dot(IK, IQ[h]), 0) * iw[h])`. Signed weights are already scaled
  as in `src/models/deepseek41.cpp` before `lightning_indexer.comp`. The chosen
  D512 shape has scale 1/64. Only masks +0 and −∞ are valid. Fixed F32 summation
  order makes the test deterministic. The production vector reduction can round
  differently.
* The diagnostic selector supports at most 64 candidate rows. Scores descend,
  ties prefer lower row IDs and missing picks use −1. The graph can select across
  blocks, sort selected IDs in ascending order before attention and mask invisible
  entries. This test checks its own stable ordering against an independent CPU sort.
* Gather writes only selected K vectors in F32 and zeroes sentinel rows. Tests
  poison unselected main keys and invisible index entries, repeat an ID and cover
  ties, short lists, signed zero, nonfinite values, invalid scales, shape errors
  and truncated buffers. A nonzero status discards the entire dispatch, even if
  another workgroup wrote valid rows.

The program checks each submission against the CPU oracle and includes spare
workgroups. It requires 32 pack, 28 score, 24 gather and 16 selection submissions,
including 76 rejection cases. It copies the arrays between host and mapped
buffers for each dispatch. The reported nanoseconds sum queue submission through
fence completion per operation, including rejected inputs and possible first-use
costs. They do not measure throughput in a model or memory savings of a full
context. A backend implementation still needs GPU-resident dependencies, actual
block selection and masks, graph integration and a comparison using the target
driver.

## Optional GGML graph test on Lavapipe

`GGML_VULKAN_DSV41_KV_TEST` defaults to OFF. The test target links only to
`ggml-base` and `ggml-vulkan`. Build from a full source checkout in a fresh
directory. Use an isolated Linux environment with only the Mesa Lavapipe ICD,
no physical device nodes, Vulkan build headers and a local Shaderc checkout
including its dependencies.

```sh
cmake -S . -B build-kv-graph -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DGGML_VULKAN=ON -DGGML_VULKAN_DSV41_KV_TEST=ON \
    -DGGML_VULKAN_SHADERC_SOURCE_DIR="${SHADERC_SRC:?set the local Shaderc source path}" \
    -DGGML_BACKEND_DL=OFF -DGGML_CPU=OFF -DGGML_NATIVE=OFF \
    -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF
cmake --build build-kv-graph -j1 --target test-dsv41-kv-ggml
env -i PATH=/usr/bin:/bin HOME="$PWD/build-kv-graph" LP_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json GGML_VK_VISIBLE_DEVICES=0 \
    build-kv-graph/bin/test-dsv41-kv-ggml --ggml-lavapipe
```

The backend embeds the two standalone GLSL files and registers four Shaderc
recipes. They compile on demand. The private builder creates a single
`GGML_OP_CUSTOM` view on an I32 workspace with an F32 input. A distinct non-null
CPU callback marks the run invalid. The harness requires an allocated graph
on llvmpipe and calls the Vulkan backend directly. It also checks refusal of
a different callback and malformed descriptors. There is no model flag or
CPU scheduler path.

The test repeats all 100 individual cases above. Four more graphs execute
pack, score, diagnostic rank and gather with three Vulkan memory barriers.
Each graph must reconstruct every expected cache, query, score, ID and selected
value without intermediate host reads or a dense K reconstruction. Four
further graphs inject a nonfinite input over a previously valid cache. Later
workgroups can finish and write memory after an error. The host rejects the
whole result when the sticky status is nonzero. This test has no persistent
cache or rollback.

For each graph, the host initializes two tensors, then reads the workspace
and checks that the original input stayed intact. The timing covers
`ggml_backend_graph_compute` only and may include first-use compilation.
The `rank64` stage uses the standalone selector and its -1 sentinel. It
cannot implement the model's block selection or attention ordering. No
production cache, sparse attention, model logits, physical GPU timings or
long-context limits are tested here.

## Optional GGML graph test on RADV

The experimental S1 target is off by default. Keep the software test options
above and add `-DGGML_VULKAN_DSV41_KV_RADV=ON` in a fresh build directory.
Keep `GGML_CPU=OFF` and `GGML_VULKAN_DSV41_KV_TEST=ON`. Build both targets.

```sh
cmake --build build-kv-graph -j1 --target test-dsv41-kv-ggml test-dsv41-kv-ggml-radv
```

Run the software control first. In that same isolated software environment,
`test-dsv41-kv-ggml-radv --ggml-radv` must exit 3 with
`kv_ggml_radv denied=environment` before initializing a Vulkan device.

For the physical test use a separate, non-root sandbox with only the render
node 226:128, no KFD, no network and no models. A supervisor must enforce
resource limits, a process timeout and exclusive access to the device.
Use `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json`,
`GGML_VK_VISIBLE_DEVICES=0` and `GGML_VK_STRICT_UMA_HEAP_SPLIT=1`.
The [placement compatibility rules](DEEPSEEK41.md#vulkan-option-names) apply to this test as well.
The hardware executable accepts only `--ggml-radv`. It requires one
integrated RADV 1002:1586 device with matching DRM identity, Vulkan 1.2
or higher and buffer device address support.

Each graph places the input and guarded workspace in one mapped device
buffer with memory property flags 14. The backend checks alignment,
ranges and descriptor limits. Its private counters must report 132 dispatches
(40 pack, 36 score, 32 gather and 24 rank) and 24 inter-stage barriers.
The same scalar oracle checks all 108 graphs, including 80 expected
rejections. Any CPU callback during execution fails the run.

The GGML path compiles its four embedded GLSL recipes with Shaderc on
demand. The standalone `--physical` runner uses separately compiled modules.
No binary identity between the two SPIR-V sets is assumed. The graph probe
measures neither model quality nor persistent KV cache behavior.

## Recorded software checks

The standalone llvmpipe run matched the CPU oracle on 24 positive submissions and rejected the other 76 as expected.
The four modules compiled with `glslc`, passed structural checks and executed. The environment lacked `spirv-val`.

In **experiment 47** the GGML test container exited 0, but the outer controller exited 3 (`trial_passed=false`).
It required the device description from an earlier run with `GGML_VK_DISABLE_COOPMAT=1`. With that variable unset, llvmpipe reported `KHR_coopmat` for matrix cores.
The four test kernels use scalar arithmetic. The backend checks both CPU device type and the Mesa llvmpipe driver ID.

A separate offline review reproduced the refusal, changed only the expected capability line and rechecked the archived output.
The program reported 28 positive cases and 80 expected rejections across the 100 individual graphs and eight chains, with zero CPU callback fallbacks.
The original refusal stands. The archive has no intermediate tensor dump, loader trace or independent SPIR-V validation.
