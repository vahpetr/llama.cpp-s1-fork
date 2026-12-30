# Hy4.1 T2 host packing for Radiance 2.14.0

This experimental build reuses an existing CPU transpose from [Deadcode and the Radiance contributors](https://git.stilldeadco.de/radiance/radiance-ro/src/commit/9de96b5faed138c869a36611e8f269d229454c4c).
The [Apache 2.0 license](../LICENSE) and [upstream notices](../NOTICE) accompany the source. Keep them with derived binaries. Model weights, FFmpeg and ROCm have separate terms.

## Exact scope

The original libhalo callback in `kernelcommon/rad_iqr_layout.h` moves the input one bit at a time for trellis tables. [prepare.py](prepare.py) derives a private copy of that host callback from `libhalo/halo_iqr_layout.cpp`. It selects the AVX2 implementation from `libr4d/r4d_hsimd_kernels.cpp` for one 4-bit trellis tile geometry. All conversions, MAD table verification and error handling around the tile remain upstream code. This is a bit permutation. It does not requantize the model.

[hy41-host.patch](hy41-host.patch) adds guarded calls for loading and for repeated file-tier reads. The checks include TP 1, libhalo `moe_gemm_iqr`, 512 experts, top 16, `i8a8h`, 3072 × 1536, the T2 gate/up plane roles and dimensions, `r4d.iqr.w`, and x86-64-v3 support. The original callback handles every other case, including scales and down projections. The first use of each qualifying operand (2 or 6) on each path compares all 2,359,808 output bytes with the loaded plugin. Any mismatch returns an error before publishing. The additional temporary buffer is released immediately. This path still reads and transforms file-tier experts on demand. No additional copy of the checkpoint is stored.

## CPU probe on the original weights

Use an idle machine with a Linux filesystem supporting direct I/O, x86-64-v3, g++ 13 with C++20, Python 3.10+, git and bubblewrap with user namespaces. Set `checkout` to an unmodified clone of Radiance containing commit `9de96b5faed138c869a36611e8f269d229454c4c`, `pack` to this directory and `model` to the [T2 RAD1 file](https://huggingface.co/AlwaysFartin/Hy4.1-Flash-Unc-IQR4-W4NL-ENGFP8-DFly/tree/dbebfaa14bb7baa5a982efe19b60418e62ff2369). Use a regular file with one link. The initial local receipt scans all 152,103,153,664 bytes once. Keep the receipt private on that machine.

```bash
receipt_dir=$(mktemp -d)
python3 -IB "$pack/receipt.py" "$model" "$receipt_dir/t2.json"
bash "$pack/probe.sh" "$checkout" "$model" "$receipt_dir/t2.json"
```

[Measured CPU results](control-2026-12-30.json) cover six real experts, IDs 0 and 511 of layers 1, 21 and 41. Alternating the original and accelerated callback, we compared all 36 outputs, checked trailing guards and reversed all six layouts with the original plugin. Per-expert medians over five timed pairs after a warm-up were 57.30–57.46 ms for the original callback and 0.432–0.437 ms with AVX2. Timings exclude storage reads, verification, other layers and GPU work. They do not measure end-to-end inference.

## Build the isolated server

Follow the existing FFmpeg SDK preparation for the Radiance port. Use the same ROCm path, CMake and Ninja directories and verified SDK. The build archives the pinned commit, applies the patch to an independent tree, compiles the AVX2 code in its own translation unit, and checks runtime dependencies, exported symbols and source identities. The output is a private directory with `radiance-t2`, `runtime.sha256`, `LICENSE` and `NOTICE`. The binaries depend on the exact build toolchain.

```bash
bash "$pack/build-server.sh" "$checkout" "$ROCM_PATH" \
  "$(dirname "$(command -v cmake)")" "$(dirname "$(command -v ninja)")" "$work/sdk"
```

The server is an **experimental** alternative for the matching 2.14.0 runtime. It still requires the separate `libhy1151.so` attention plugin. In an isolated test container, use the executable as a read-only bind at `/opt/radiance/bin/radiance` and the plugin under `/opt/radiance/share/radiance/kernels/libhy1151.so`. Verify both digests before use. Check `HY41_PACK path=load` and `HY41_PACK path=ssd` with `reference_rc=0` on the actual model. The probe alone does not establish that either path was selected by a running server.
