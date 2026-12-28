# Packed CPU cache for DeepSeek 4.1

Patch 0585 is a numerical experiment. Set `LLAMA_DSV41_KV_CPU` before creating the context.
Leave it unset to keep the previous graph.

| Value | Persistent CSA and HCA rows | Index query |
| --- | --- | --- |
| Unset | Existing F16 path in the test | Existing arithmetic |
| `qdq` | Quantize and immediately decode. Store the reconstructed BF16 values in F32. | MXFP4 round trip |
| `packed` | Store the actual NVFP4 key and MXFP4 index bytes together. | Same MXFP4 round trip |

Use a single CPU backend with no devices or GPU layers, F16 raw K and V, dense causal attention,
one sequence, exactly 256 context cells, microbatch at most 64 and no snapshots.
Disable Flash Attention, KQV and operation offload. Expert caching and KV file offload must be off.
The main head width must be 64 or 512 and the index width must be 128. Other values of the
setting are rejected, including `0`. Saving or restoring state is unsupported.
A codec error invalidates the context. Recreate it before the next decode.

The [codec](../../src/llama-dsv41-cpu.h) rounds post-rotation inputs to BF16.
Each main block of 64 coordinates stores four E4M3FN scales and 32 E2M1 payload bytes.
Each index block of 32 stores one E8M0 scale and 16 E2M1 bytes.
The first half of each scale group uses the low nibbles.
A combined row takes 104 bytes for D64 or 356 for D512.
The raw sliding window and compressor state keep their existing formats.

The [graph](../../src/models/deepseek41.cpp) decodes visible rows into a temporary F32 tensor.
It zeroes hidden rows, including padding. A dummy write to the last cell stays masked.
The indexer uses GGML arithmetic on the reconstructed rows. Dense attention still casts compressed K to
the raw cache type. The key codec, rounding of index queries and keys, F32 indexer input and selected
positions can all affect the result compared with the default.

## Independent row check

Use Linux x86-64, GCC with C++17 and Python 3.10 or later. Run from the repository root.
This check covers D64, D512 and standalone index rows, including signed zeros and rounding ties.

```bash
set -eu
umask 077
work=$(mktemp -d)
g++ -std=c++17 -O1 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=undefined \
    -Isrc tests/s1/test-dsv41-codec.cpp -o "$work/codec"
python3 -IB tests/s1/check_dsv41_kv_cpu.py --codec "$work/codec"
```

## Synthetic graph check

A static CPU build exposes the internal buffers to the manual test. Use a fresh build directory.
The [six-layer Engram export](DEEPSEEK41.md#linux-cpu-checks) supplies both fixtures.
Adding `--dsv41-kv-d512` selects the larger attention geometry in the generator, probe and checker.
The generator also accepts the previous spellings `--s1-engram`, `--s1-skipped-rows`
and `--s1-kv-d512`. The probe and checker accept both spellings of the D512 option.
The probe verifies the loaded shape before running any graph.

| Profile | Q heads | KV heads | K and V width | RoPE | Output groups | SWA | Index | Candidate block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Default D64 | 8 | 1 | 64 | 32 | 8 | 32 | 64 × 128 | 4 |
| D512 | 64 | 1 | 512 | 64 | 8 | 128 | 32 × 128 | 8 |

Both use embedding width 512, Q and output ranks 64 and 32, six layers, eight experts,
a vocabulary of 128 and a 256-cell context. The 75 forced IDs fit inside the D512 sliding window.
The same sequence crosses the D64 window boundary.

The first F32 run derives the mixed-weight control locally by quantizing the expert and Engram tensors.
No checkpoint or tokenizer download is required.

```bash
(
    set -euo pipefail
    umask 077
    cmake -S . -B build-kv-cpu -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG -fno-fast-math -ffp-contract=off' \
        -DCMAKE_C_FLAGS_RELEASE='-O2 -DNDEBUG -fno-fast-math -ffp-contract=off' \
        -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BACKEND_DL=OFF -DGGML_CCACHE=OFF \
        -DGGML_BLAS=OFF -DGGML_VULKAN=OFF -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_SYCL=OFF \
        -DGGML_OPENCL=OFF -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=ON -DBUILD_SHARED_LIBS=OFF \
        -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_MTMD=OFF \
        -DLLAMA_SUBPROCESS=OFF -DLLAMA_OPENSSL=OFF
    cmake --build build-kv-cpu -j2 --target test-llama-archs test-dsv41-kv-cpu
    bin="$PWD/build-kv-cpu/bin"
    audit="$PWD/tests/s1/check_dsv41_kv_cpu.py"
    dir=$(mktemp -d)
    printf 'Synthetic outputs in %s\n' "$dir"
    for width in 64 512; do
        options=()
        if [ "$width" = 512 ]; then options=(--dsv41-kv-d512); fi
        mkdir "$dir/$width"
        cd "$dir/$width"
        mkdir s1 quant
        env -i PATH="$PATH" LC_ALL=C OMP_NUM_THREADS=1 TEST_ARG_HARDWARE_CONCURRENCY=1 \
            "$bin/test-llama-archs" -a deepseek41 -s 1 --dsv41-engram "${options[@]}" -o s1
        for threads in 1 2; do
            for model in s1 quant; do
                label=$model
                if [ "$threads" = 2 ]; then label=${model}2; fi
                env -i PATH="$PATH" LC_ALL=C LLAMA_DSV41_SPARSE=0 OMP_NUM_THREADS="$threads" \
                    OMP_THREAD_LIMIT="$threads" "$bin/test-dsv41-kv-cpu" "$model" "$threads" "${options[@]}" \
                    >"$label.report" 2>"$label.log"
            done
        done
        python3 -IB "$audit" --graph "${options[@]}" | tee results.json
    done
)
```

The [probe](../../tests/s1/test-dsv41-kv-cpu.cpp) supplies the same 75 token IDs to each graph and
outputs the last vocabulary row for each of 18 steps. It overrides top-k to 8 and candidate blocks
to 4 so selection actually discards visible rows. Each graph must repeat after clearing the context.
The test rejects unsupported profiles, verifies that disabled state operations leave a sentinel intact,
and corrupts a visible packed scale to check that the context refuses further work.

The [independent checker](../../tests/s1/check_dsv41_kv_cpu.py) compares the actual bytes and every
visible reconstruction against the scalar Python calculation. It rebuilds visibility by batch and ratio,
checks index queries, top-k positions, candidate blocks and masks, and requires identical outputs for
QDQ and packed storage. The cross-thread comparison is a strict regression check for this fixture.
It makes no guarantee about other builds or backends.

For D512, two 256-cell compressed buffers require 655360 bytes for F16, 1310720 for QDQ
and 182272 for packed storage. Raw F16 SWA takes 1572864 bytes across six layers.
These are expected tensor sizes. The checker verifies them separately from the reported
whole cache and compute allocations. The largest test batch has 32 queries.

## Earlier D64 measurements

In an AVX2 CPU check of these runtime sources on the two synthetic fixtures, both modes agreed
bit for bit on all 2,304 logits per fixture. Each had 250 of 300 masks discard visible positions.
The default and packed top token agreed at 16 of 18 positions in each fixture.

| GGML buffer bytes per fixture | Default | QDQ | Packed |
| --- | ---: | ---: | ---: |
| CSA and HCA | 196608 | 393216 | 53248 |
| Raw SWA | 196608 | 196608 | 196608 |
| Whole cache including compressor state | 394752 | 591360 | 251392 |
| Compute allocation, maximum sampled | 15171776 | 13074624 | 13074624 |

The graph includes a reconstruction tensor of up to 196608 bytes per observed node and an index query
conversion of up to 1048576 bytes. These temporaries belong to the compute allocation. The values above
exclude model weights, process overhead, stack scratch, instrumented dumps and workspaces outside those
GGML buffers. Scheduling and reuse affect the compute allocation. Only the row check exercised D512 in that run.
This evidence covers neither full checkpoint quality nor long-context memory, GPU inference or speed.
