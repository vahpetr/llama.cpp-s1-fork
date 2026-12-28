# Packed post-RoPE rows on software Vulkan

This isolated experiment tests conversion, scoring, selection and selective decoding
against the scalar [CPU reference](KV_CPU.md). It requires no weights. It has no
model switch, Vulkan backend registration, cache state API or physical device test.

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
c++ "${flags[@]}" -DS1_LVP tests/s1/test-dsv41-kv-vulkan.cpp -o "$out/kv" -lvulkan
(cd "$out" && env -i PATH=/usr/bin:/bin HOME="$out" LP_NUM_THREADS=1 \
    VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json ./kv --lavapipe)
```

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
