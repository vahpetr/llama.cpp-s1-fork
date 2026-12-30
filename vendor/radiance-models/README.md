# Additional gfx1151 model plugins

`[TAG_RAD1_MODELS]` · DIAG 0620

The [optional build](../../tools/rad1-direct/build-models.sh) creates an isolated RAD1 text engine,
the upstream foreground server and three separate plugin directories. The regular GGML targets
and the [0619 base engine](../radiance/IMPORT.md) remain available. No external Radiance
installation, checkout, FFmpeg or system service is needed to build the port.

## Build and verify

Use the Linux x86-64 [0619 toolchain](../radiance/IMPORT.md#build-from-the-fork-root), GNU patch,
GNU coreutils, g++ with C++20 and Python 3.10 or later. Set `ROCM_PATH` to the ROCm SDK.
Run these commands at the fork root.

```bash
tool=tools/rad1-direct/build-models.sh
out="$PWD/build/rad1-models"
bash "$tool" --verify
bash "$tool" "$ROCM_PATH" "$out"
(cd "$out" && sha256sum -c runtime.sha256)
export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RADIANCE_HOME="$out/radiance_home"
"$out/bin/llama-rad1-direct" --self-test
```

The build checks both model-specific plugins with CPU fixtures and checks the DeepSeek route predicates.
The [plugin builder](../../tools/rad1-direct/build-model-plugins.sh) pins compilation unit IDs
for the HIP translation units. SDK and compiler versions still affect the binaries.
For a Hy packing comparison use a separate output directory and append `--stock-pack`.
To compare against the original engine, append `--control /path/to/radiance-git` in another
fresh build directory. This archives the pinned Git object without applying the 0613, 0606
or 0608 changes. Both arms build the same driver and supplemental plugins.

## Select one model

Use the base `RADIANCE_HOME` above for Mistral 5 Nano, Flash-Next, Qwen4 35B A3B and Muse
Glimmer 1.5. Keep the matching `architectures/` and `kernels/` subdirectories together.
For each disk profile, add its own plugin directory and the gfx1151 fallback as shown below.
Keep `libhalo` ahead of `libr3d` in the search order. Adding `libr3d` to the Qwen profiles
also changes their `router_topk` selection.

| Model | Set `RADIANCE_HOME` | Text settings |
|---|---|---|
| DeepSeek V4.1 Flash 1214 | `"$out/optional/deepseek41:$out/radiance_home:$out/optional/gfx1151"` | FP8 KV, 0 speculative tokens, `libgg1151` and `libr3d` |
| Hy4.1 Flash T2 | `"$out/optional/hyv4flash:$out/radiance_home:$out/optional/gfx1151"` | i8 KV, 0 speculative tokens, `libhy1151` and `libr3d` |

Use the [profile generator](../../tools/rad1-direct/model-config.py) with the local model file
and an unused loopback port. Follow the [configuration and ABI checks](../../docs/s1/KNOBS.md#rad1-model-profiles).
Both disk profiles use `expert_tiered`, 4,096 MiB of host pool, at least 10,240 MiB of host headroom,
`weights-disk-tier: true`, `ngram-placement: disk`, TP 1, one sequence, 8,192 positions
and a 128-token batch limit. Keep audio disabled and omit `vision-tower-placement`.
The Hy T2 three-proposal DFly2.1 profile is for CPU planning only in 0620. The engine
expects `dfly.logit_correct_*` names for seven tensors recorded as `dfly.lc_*` in T2.

Set `CONFIG` and the matching `RADIANCE_HOME` before the CPU check.

```bash
"$out/bin/llama-rad1-direct" --plan --config "$CONFIG" --prompt "The capital of Japan is" --generate 32
```

For actual inference remove `--plan` only with an exclusive GPU and sufficient free host
memory. For foreground HTTP serving use `"$out/bin/radiance" --config "$CONFIG"` with a
loopback address and unused port. Run one process at a time. Verify plugin selection, mapped
tables, actual expert transfers and speculative depth in the running engine. CPU plans
check metadata and declarations, leaving these runtime checks and long-context quality open.

## Provenance and limits

[SHA256SUMS](SHA256SUMS) covers 30 additional `libr4d` and 138 `libr3d` files copied by `git archive` from
Radiance `9de96b5faed138c869a36611e8f269d229454c4c`, ABI 54. Copyright 2026 Deadcode and the
radiance contributors. Retain the [Apache-2.0 license](../radiance/LICENSE), [NOTICE](../radiance/NOTICE),
[GGML license](../../deploy/radiance/port/LICENSE.ggml) and supplied third-party licenses.
Run `bash "$tool" --verify /path/to/radiance-git` for an independent byte comparison.
[overlays.sha256](overlays.sha256) identifies the fork inputs applied to private build copies.

* The full upstream `libr3d` target supplies DeepSeek's mHC, sparse attention, index and
  embedding operations on gfx1151. The manifest includes its 136 source and header inputs,
  CMake project and required self-test source. Both builds retain the original table and kernel bodies.
* [0605 and 0606](../../deploy/radiance/port/README.md) add GPU operations for the GGML
  encodings in DeepSeek and use validated first-pass route counts in the narrow 8,192/128 AR
  configuration. Engram lookup still uses the engine's disk-mapped table path.
* [0607](../../deploy/radiance/hy41-gfx1151/README.md) supplies Hy MLA, iHC, Engram, BF16
  indexing and DFly selection. The optional FP8 indexer is absent.
  [0608](../../deploy/radiance/hy41-gfx1151/pack/README.md) uses AVX2 for eligible T2 gate/up
  packing, comparing the first result for each operand and path with the plugin. Inspect
  `HY41_PACK` lines for `reference_rc=0` on load and SSD reads.
