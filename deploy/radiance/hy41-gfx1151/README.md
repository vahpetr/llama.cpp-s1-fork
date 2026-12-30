# Hy4.1 Flash attention for Radiance on gfx1151

This experimental HIP plugin targets [Radiance 2.14.0, ABI 54](https://git.stilldeadco.de/radiance/radiance-ro/src/commit/9de96b5faed138c869a36611e8f269d229454c4c).
Its input is a Radiance RAD1 model. The plugin does not change llama.cpp, load GGUF, or implement an HTTP service.
The fixture is [Hy4.1 Flash Uncensored T2](https://huggingface.co/AlwaysFartin/Hy4.1-Flash-Unc-IQR4-W4NL-ENGFP8-DFly/tree/dbebfaa14bb7baa5a982efe19b60418e62ff2369).

## Scope

| Function | Registered operators |
| --- | --- |
| Compressed and windowed attention | `mla_attn_paged_sink`, `mla_attn_sel_sink`, `attn_kv_sink`, `mla_project_kv`, `mla_kv_split` |
| Exact BF16 indexer and draft selection | `idx_pool_gated`, `idx_score`, `dfly_sel` |
| Residuals and gating | `ihc_pre`, `ihc_post`, `gate_mul` |
| Engram | `engram_ids`, `engram_ids_multi`, `engram_norm`, `engram_gate` |

`rows.py` extracts shape constraints, scratch sizes and dispatch records from the pinned `libr4d/r4d_rows.cpp`.
`plugin.cpp` publishes these records only on gfx1151 with KFD access. Other operations, including IQR and W4A8 expert GEMMs, still require the stock Radiance libraries.
Leave the indexer in the default exact mode. This plugin does not provide the optional FP8 indexer.

Changes to the upstream RDNA 4 implementation in [gfx1151.patch](gfx1151.patch) are limited to the following files.

* `r4d_gdn_wmma.h`, `r4d_attn_kv_sink_h256.hip`, `r4d_mla_kv_bf16.hip` and `r4d_mla_sink.hip` adapt wave32 WMMA to gfx11. [rdna35.h](rdna35.h) exchanges fragments between lanes 16 apart to duplicate 16 input values per lane. It permutes the existing FP32 accumulator before WMMA and reverses the permutation afterwards. Q.K uses BF16. The dense sink's P.V path uses FP16. Projecting KV uses row loads instead of the gfx12 transpose load. The port limits MLA to a single head group per block and uses a separate reduction when splitting work.
* `r4d_common.h` uses the HIP workgroup barrier in place of gfx12-only wait instructions.
* `r4d_idx_pool_gated_f32.hip` rejects the unsupported FP8 launch. Only the BF16 path is registered.

## Build and test on CPU

Use Linux with a merged `/usr`, git, GNU patch, Python 3, g++ with C++20, bubblewrap with user namespaces and a ROCm SDK.
The SDK must contain `llvm/bin/clang++`, `lib/libamdhip64.so.7`, `amdgcn/bitcode` and `include/hip`.
The measured build used ROCm 7.13.0, AMD clang 23.0.0git (43215c73116c407735c85a180d174f718798c328, patch 2506c552d8428e2cc1778bef048b20f818e06bb3) and g++ 13.3.0.
The build fixes a distinct HIP compilation unit ID per source file so moving the source tree does not change symbol names. Compiler, runtime and linker versions still matter.
Set `ROCM_PATH` to the SDK root. Run these commands from this directory in one Bash shell.

```bash
set -euo pipefail
src=$(mktemp -d)
git -C "$src" init -q
git -C "$src" fetch --depth=1 https://git.stilldeadco.de/radiance/radiance-ro.git 9de96b5faed138c869a36611e8f269d229454c4c
log=$(mktemp)
bash build.sh "$src" "$ROCM_PATH" | tee "$log"
build=$(sed -n 's/^output=//p' "$log")
(cd "$build" && sha256sum -c runtime.sha256)
```

The build only reads the specified commit via `git archive`. It applies a zero-context patch to an isolated copy and runs the layout test and stock CPU reference with no GPU devices.
The resulting `libhy1151.so` is a loadable kernel library. For a compatible Radiance container the read-only destination is `/opt/radiance/share/radiance/kernels/libhy1151.so`.
Check device results and model compatibility before considering a service.

An optional test reads 24 block-zero tensors. It downloads 14,680,064 bytes of metadata and 147,595,400 bytes in three ranges over HTTPS.
Each response requires status 206, the correct byte interval and a pinned SHA-256. No remote code is loaded.
The second command verifies an existing fixture offline.

```bash
data=$(mktemp -d)
python3 -IB t2.py "$data" --fetch --layer0 > "$data/inventory.json"
python3 -IB t2.py "$data" --layer0 > /dev/null
bash build-layer.sh "$build" "$ROCM_PATH" "$data"
(cd "$build" && sha256sum -c layer.sha256)
```

## Optional isolated GPU tests

Use one **idle, dedicated** gfx1151 with CWSR enabled. The sample assumes one accessible KFD node and one render device in the same group.
On a shared system follow the local reservation, memory admission, monitoring and recovery procedures before using the device.
Docker's host-memory limit alone does not bound AMD GPU memory allocations. No ports, full checkpoint or pre-existing server are required.
The following example assumes the pinned image is already present locally.

```bash
img=stilldeadcode/radiance@sha256:4ffffc0fc6415aedb17a276ee1eb28c2e49bb73b7756714040c02ae59ef571b2
test "$(cat /sys/module/amdgpu/parameters/cwsr_enable)" = 1
gid=$(stat -c %g /dev/kfd)
test "$(stat -c %g /dev/dri/renderD128)" = "$gid"
run_hy1151_probe() {
    local program=$1 mode=$2
    shift 2
    docker run --rm --pull never --network none --read-only --init --no-healthcheck \
        --cap-drop ALL --security-opt no-new-privileges --ipc private --user 65532:65532 \
        --group-add "$gid" --device /dev/kfd:/dev/kfd:rw --device /dev/dri/renderD128:/dev/dri/renderD128:rw \
        --pids-limit 128 --ulimit core=0:0 --cpus 1.5 --memory 1g --memory-swap 1g \
        --tmpfs /tmp:rw,nosuid,nodev,noexec,size=32m,mode=1777 --env HOME=/tmp --env TMPDIR=/tmp \
        --mount "type=bind,src=$build/libhy1151.so,dst=/probe/libhy1151.so,readonly" \
        --mount "type=bind,src=$build/$program,dst=/probe/$program,readonly" "$@" \
        --entrypoint /usr/bin/busybox "$img" timeout -s KILL 16 "/probe/$program" "$mode"
}
run_hy1151_probe device-test --small
run_hy1151_probe device-test --bench
```

If the optional layer fixture is available, expose only the three checked files to the unprivileged process.

```bash
sample=$(mktemp -d)
binds=()
for file in attention.bin hyper.bin index.bin; do
    install -m 0444 "$data/$file" "$sample/$file"
    binds+=(--mount "type=bind,src=$sample/$file,dst=/probe/$file,readonly")
done
run_hy1151_probe device-layer --layer0 "${binds[@]}"
```

## Evidence

[Measured results](ops-2026-12-30.json) include memory samples and timings. The small and extended suites overlap.

| Suite | Passing cases | Output values | Observed GTT increase |
| --- | ---: | ---: | ---: |
| Synthetic, small | 16 / 16 | 195,667 | 148 MiB |
| Synthetic, extended | 29 / 29 | 1,008,723 | 214 MiB |
| T2 block-zero fixtures | 9 / 9 | 323,860 | 176 MiB |

The device test checks input immutability and guard bytes. Integers must match exactly.
The per-value error limit is `0.0008 + 0.013 × abs(reference)` for BF16 and `0.00003 + 0.0002 × abs(reference)` for FP32.
The largest observed absolute differences were 0.001953125 in the extended suite and 0.00048828125 in the block-zero test.
Timed cases report the median of nine HIP event intervals after one warm-up. These exclude host transfers.
Layer fixtures use real projection weights, synthetic embeddings and CPU-computed intermediate activations. Each GPU operation is checked independently.
This does not establish a full forward pass, generation speed, or model quality.

Radiance metadata-only graph checks at 8,192 tokens, TP1, i8 KV and batch 128 resolved 521 plugin calls in autoregressive mode and 546 with DFly3, including five `dfly_sel` calls.
The loader requires separate stock libraries and the full T2 checkpoint for actual text generation.
Only use the code with compatible model and runtime licenses.

## License

This source package is distributed under [Apache-2.0](LICENSE).
The original kernel code and upstream declarations are Copyright 2026 Deadcode and the radiance contributors.
Retain the upstream [NOTICE](NOTICE) and license with distributions of derivative builds.
No model weights, executable binaries or container layers are included.
