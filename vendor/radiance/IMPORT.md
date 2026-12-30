# S1 direct RAD1 engine

`[TAG_RAD1_DIRECT]` · DIAG 0619 · Linux x86-64, gfx1151

The optional driver and server use the Radiance engine, scheduler and HIP plugins in a separate
process. They share neither the GGML graph nor the slot files of `llama-server`. The normal build
and deployment of llama.cpp are unchanged.

## Origin and scope

* [Radiance 2.14.0, ABI 54](https://git.stilldeadco.de/radiance/radiance-ro/src/commit/9de96b5faed138c869a36611e8f269d229454c4c/),
  commit `9de96b5faed138c869a36611e8f269d229454c4c`, tree `acf53703bf9318cd9771a71289b8d212a9ce63c5`.
  Copyright 2026 Deadcode and the radiance contributors, [Apache-2.0](LICENSE).
  Retain [NOTICE](NOTICE), this change record and the third-party licenses copied to `licenses/`
  by the build. Model weights and configuration files are supplied separately.
* [build-verify.sh](../../tools/rad1-direct/build-verify.sh) lists the exact paths selected with
  `git archive`. The 1,025 files include the engine, five architecture plugins, kernel sources,
  shared headers, build inputs and third-party dependencies checked by `vendor/SHA256SUMS`.
  The manifest hashes sorted relative file names and SHA-256 sums, excluding only this file and
  the local `.gitattributes` preserving upstream whitespace.
* S1 modified only [libhalo/halo_moe_iqr.hip](libhalo/halo_moe_iqr.hip). In `dot_run`, for runs of one
  or two expert rows, change 0613 centers the integer dot before scaling to eliminate cancellation
  from the large floating-point bias. This can change model results. The final line records the
  modification. The file through the preceding line has SHA-256
  `8bb41d8810994452785676684e8383308fa1836d0dee01412f7e38c1eb983f64`.

| Model family | Compiled architecture |
|---|---|
| Qwen3.8 Flash-Next and Qwen4 35B A3B | `qwen4exp_fp8` |
| Muse Glimmer 1.5 | `museglimmer` |
| Mistral 5 Nano | `mistrallarge5` |
| DeepSeek V4.1 Flash | `deepseek41` |
| Hy4.1 Flash | `hyv4flash` |

Plugin presence alone does not establish support for a particular checkpoint, draft, memory budget
or context length. The driver checks kernel coverage during engine startup.

## Build from the fork root

Use CMake 3.24 or newer, Ninja, a C++20 compiler and a ROCm SDK with `bin/hipcc`,
`llvm/bin/clang++`, `lib/libamdhip64.so.7` and `lib/libhsa-runtime64.so`. Set `ROCM_PATH` to
that SDK. There is no separate Radiance install, checkout or network step.

```sh
bash tools/rad1-direct/build-verify.sh
cmake -S . -B build -G Ninja -DLLAMA_RAD1_DIRECT=ON -DLLAMA_RAD1_ROCM="$ROCM_PATH"
cmake --build build --target llama-rad1-direct
cmake --build build --target llama-rad1-server    # optional upstream server
```

For the driver alone, `bash tools/rad1-direct/build.sh "$ROCM_PATH" "$PWD/build/rad1-direct"`
runs the isolated build directly. Set `CMAKE_BUILD_PARALLEL_LEVEL` to adjust its default of four jobs.
For an offline source comparison, pass a local Radiance Git path to `build-verify.sh`. The optional
third argument to `build.sh` selects a pristine source tree for a control build in a separate output
directory. Both builds use the same [driver](../../tools/rad1-direct/driver.cpp).

## Run

Set `CONFIG` to a local Radiance YAML file with one local RAD1 model, TP 1, one sequence,
`all_vram`, and explicit context, GPU memory and speculative token budgets. The driver requires one
visible gfx1151 wave32 device. Use the paired `radiance_home` with its `architectures/` and `kernels/`
directories, including `libhalo`, `libgeneric`, `libavx`, `libref` and `spechub`. Keep the same
directories and licenses with a relocated executable.

For this text-only build, set `mm-max-patches: 0`, omit `vision-tower-placement` and leave audio
disabled. The decoder-free engine has no vision tower to place on disk. Keep
`ngram-placement: disk` for the separate Flash-Next n-gram table. See the
[benchmark controls](../../docs/s1/KNOBS.md#rad1-direct-engine) for prefix replay.

```sh
out="$PWD/build/rad1-direct"
export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RADIANCE_HOME="$out/radiance_home"
(cd "$out" && sha256sum -c runtime.sha256)
"$out/bin/llama-rad1-direct" --self-test
"$out/bin/llama-rad1-direct" --plan --config "$CONFIG" --prompt "The capital of Japan is" --generate 32
```

The last two commands are CPU checks. For actual inference, reserve GPU and host memory first and
run one process at a time. The driver sends a completion in process and opens no HTTP port.

```sh
"$out/bin/llama-rad1-direct" --config "$CONFIG" --prompt "The capital of Japan is" --generate 32
```

For persistent serving, configure a loopback address and unused port in the YAML file, then run
`"$out/bin/radiance" --config "$CONFIG"` in the foreground. This is the upstream server entry point.
Building the target neither starts a service nor registers one.
