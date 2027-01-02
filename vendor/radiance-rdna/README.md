# Radiance HIP kernels for RDNA 3.5 and RDNA 4

`tools/rad1-direct/build-rdna.sh` builds ABI 54 plugins for the RAD1
engine. It leaves the GGUF backend, running server and Docker tags intact.

| ROCm target | Specialized library | Common kernels, including vision |
| --- | --- | --- |
| gfx1150, gfx1151, gfx1152 | libhalo.so | libgeneric.so |
| gfx1200, gfx1201 | libr4d.so | libgeneric.so |

## Build

Use Linux x86-64, a HIP SDK with AMD Clang and llvm-objdump, g++, Ninja,
CMake and the [RAD1 dependencies](../radiance/IMPORT.md#build-from-the-fork-root).
In the fork root, select the target and a new output directory. Use a
separate directory for each target. Cross-compilation works without a GPU.

```bash
arch=gfx1151
out="$PWD/build/rdna-$arch"
bash tools/rad1-direct/build-rdna.sh "$ROCM_PATH" "$out" "$arch"
kernels="$out/build/radiance_home/kernels"
bash tools/rad1-direct/test-rdna.sh "$ROCM_PATH" "$kernels" "$arch"
```

The test checks the architecture of every HIP object, rejects incompatible
families and reads the ABI version, plugin type, name and `build_target`
through `dlopen`. Use trusted builds only. An optional fourth argument
selects a local Radiance repository for a byte comparison with the pinned
revision. To inspect one library without loading it, use
`check-rdna.sh ROCM_PATH PLUGIN ARCH`.

Both libraries must match the device. Point `RADIANCE_HOME` at the
`radiance_home` root and use a compatible engine and model architecture
plugins. On S1, piagent pins the active image and launch options. Never
replace libraries in a running container. The [server build](../../tools/rad1-direct/vision/README.md)
uses FFmpeg separately. Building the HIP kernels does not require FFmpeg.

## Compare device code after an update

Set `RAD_REFERENCE_KERNELS` to the directory containing a saved pair for
the same GPU before running `test-rdna.sh`. With GNU objcopy installed,
the test extracts nonempty `.hip_fatbin` sections and compares them byte
for byte. Both gfx1151 sections on S1 matched v85 Vision. Host code and
metadata can differ. Investigate any differences after a compiler or
source change and repeat the hardware tests.

## Provenance

[Radiance 2.14.0 sources](https://github.com/vahpetr/radiance-ro/tree/9de96b5faed138c869a36611e8f269d229454c4c),
Copyright 2026 Deadcode and the radiance contributors, [Apache-2.0](LICENSE),
[NOTICE](NOTICE).

The 187 unmodified files from `libr4d` under `extra/libr4d` complement the
[base import](../radiance/IMPORT.md) and [supplemental files](../radiance-models/README.md).
The build omits the experimental `isa` directory and the local `.gitignore`.
See [SHA256SUMS](SHA256SUMS) for the file list and checksums. For gfx1200
the script adjusts the description and `build_target` in a build-directory
copy of `r4d_rows.cpp`, which originally specifies gfx1201. Numbers in
source comments refer to the original GPUs. The gfx115x build keeps the
fork's IQR correction.

S1 has a Radeon 8060S (gfx1151). Qwen4 v85 Vision image recognition was
tested on that device. Other targets have cross-build and ABI checks only.
Accuracy, performance and full-model operation on those GPUs remain untested.
