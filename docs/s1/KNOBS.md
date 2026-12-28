# S1 experimental settings

See the [patch list](PATCHES.md) for scope and validation. The settings below are opt-in.

| Patch | Setting | Default | Use |
| --- | --- | --- | --- |
| 0565 | `--dsv41-engram` | off | Only for `test-llama-archs -a deepseek41 -o <dir>`. |
| 0566 | `LLAMA_MOE_CACHE_BANK_BYTES` | `0` | Positive decimal bytes limit each bank tensor. The device must report a tensor limit. `--moe-cache-mib` sets the total budget. |
| 0567 | `LLAMA_MOE_CACHE_COST`, `LLAMA_MOE_CACHE_COST_TRACE` | `off`, unset | `shadow` retains ClassLRU and `active` can replace victims. Both need fixed banks, `LLAMA_MOE_CACHE_IN_GRAPH=0`, zero CPU share and one eligible direct reader. For synthetic data only, set the trace mode to `synthetic`, `LLAMA_MOE_CACHE_WARMUP=0` and `LLAMA_MOE_CACHE_TRACE` to a new path. This creates a `.cost` sidecar. |
| 0569 | `LLAMA_MOE_CACHE_COST` | `off` | Extends 0567 without a new switch. Larger miss sets and multi-token lookups retain ClassLRU. Synthetic `.cost` files now use `MCOST2`. |
| #34914 | `--dsv41-skipped-rows` | off | Export a seven-layer fixture with `test-llama-archs -a deepseek41 -o <dir>`. Incompatible with `--dsv41-engram` and `--kv-shift`. The runtime fix has no switch. |
| 0567 / 0569 | `test-moe-cost --synthetic-trace`, `--multi-trace` | off | [Check synthetic cache decisions](#synthetic-traces) with Python 3.10+ on Linux. |
| 0577 | `LLAMA_MOE_CACHE_DIRECT_HOST` | unset | Only `1` selects aligned CPU staging for Linux Vulkan fixed banks. Request direct reads separately with `LLAMA_MOE_CACHE_DIRECT_IO=1`. Check the [stage and final read total](DEEPSEEK41.md#linux-vulkan-direct-reads) to rule out fallback. |
| 0578 / 0596 | `GGML_VK_FA_FORCE_SCALAR` | unset | Only `1` selects scalar Flash Attention for [one masked D512 query on RADV](DEEPSEEK41.md#masked-vulkan-attention), device `1002:1586`, cooperative matrix version 1. See [older spellings and conflicts](DEEPSEEK41.md#vulkan-option-names). |
| 0580 | `LLAMA_MOE_CACHE_PREAD_FD` | unset | [Record direct reads](#direct-read-observations) in a private anonymous file supplied by the controller. Linux x86-64 only. |
| 0581 | `LLAMA_MOE_CACHE_UMA_UPLOAD` | unset | Only `1` requests [mapped bank uploads](#mapped-bank-uploads) after CPU staging. |
| 0582 | `LLAMA_MOE_CACHE_PREAD_VERSION` | unset | Requires `LLAMA_MOE_CACHE_PREAD_FD`. Unset or `1` keeps version 1. Only `2` enables [file boundary records](#version-2-file-boundaries). |
| 0584 | `LLAMA_MOE_CACHE_DRAIN_FD` | unset | An inherited [private control socket](DRAIN.md) can pause new direct expert reads. Requires version 2 and a controller that verifies two clean scans. |
| 0585 | `LLAMA_DSV41_KV_CPU` | unset | [CPU experiment](KV_CPU.md) with `packed` storage or the `qdq` control. Fixed context 256, one sequence, no saved states. |
| 0586 | `--dsv41-kv-d512` | off | Select [synthetic D512](KV_CPU.md#synthetic-graph-check) in the Engram exporter, CPU probe and checker. The default test shape is D64. |
| 0587 | `--cpu`, `--lavapipe` | manual | [Standalone test](KV_SHADER.md#reproduce) only. Both modes use synthetic arrays. |
| 0588 | `GGML_VULKAN_DSV41_KV_TEST` | `OFF` | CMake option for a [software Vulkan graph test](KV_SHADER.md#optional-ggml-graph-test-on-lavapipe). Run the test with `--ggml-lavapipe`. There is no model switch. |
| 0589 | `LLAMA_MOE_CACHE_SHADOW_BANKS` | unset | Only `1` enables [four independent bank simulations](BANK_SHADOW.md). Use the [controlled host profile](#bank-comparison-on-one-route). |
| 0598 | `LLAMA_MOE_CACHE_RETENTION` | unset | [Fixed 64 GiB host banks](MOE_POLICY.md) only. Select the original `128`, a longer `512` or `1024` token half-life, or `lru`. |
| 0598 | `LLAMA_MOE_CACHE_SHADOW_POLICY` | unset | [Audit four policies](MOE_POLICY.md#guarded-capture) on one route, for example `128x2` or `4096x1`. |

The [1214 repeatability test](DEEPSEEK41.md#1214-repeatability-test) enabled 0577 and 0578 and kept `GGML_VK_DISABLE_COOPMAT` unset.
The `f32acc` flag is part of the 0578 selection criteria. It does not imply F32 arithmetic throughout the shader.
Use a separate process for the global `GGML_VK_DISABLE_COOPMAT=1` control. Even a value of `0` sets that variable and disables the KHR cooperative matrix path.

## Bank comparison on one route

Keep all 0584 [reader and controller requirements](DRAIN.md), including the private control socket and version 2 journal.
Set `LLAMA_MOE_CACHE_COST=off` explicitly. Leave both trace settings and `LLAMA_MOE_CACHE_UMA_UPLOAD` unset.
The older `LLAMA_MOE_CACHE_COST=shadow` tests a different eviction policy and is incompatible with this profile.
Use one DeepSeek 4.1 context with 40 layers, 384 experts, six choices per token and the [specified projection sizes](BANK_SHADOW.md#scope).
The effective tensor limit must be 4,095 MiB. Choose one live budget of 16, 32, 48 or 64 GiB.

The required sequence starts with a two-token capability check. Send the same 8 to 32 input IDs twice with prefix reuse disabled and request nine generated tokens each time.
Each request must produce one prefill and eight single-token decode batches, with every batch visiting all 40 layers in order.
The controller must check inputs and outputs separately. The diagnostic only sees shapes and selections.
Require one complete [aggregate record](BANK_SHADOW.md#aggregate-record) at shutdown and a successful trial.
Missing, duplicate or `invalid` reports cannot support a comparison. The four simulations replay the observed choices in memory without another weight read.
Report projected useful bytes separately from aligned reads. The projections cannot establish throughput or whether a larger live allocation fits.

## Skipped rows

The default DeepSeek 4.1 export and `--dsv41-engram` each produce six layers.
Use a fresh directory for the seven-layer export because all three write `deepseek41-moe.gguf`.
Generate it once with the test commit, then run the context test with each CPU build.

```sh
fixture=$(mktemp -d)
build/bin/test-llama-archs -a deepseek41 -s 1 --dsv41-skipped-rows -o "$fixture"
LLAMA_DSV41_SPARSE=1 GGML_SCHED_DEBUG_REALLOC=1 build/bin/test-llama-context \
    -m "$fixture/deepseek41-moe.gguf" --test '^skipped_rows$' -ngl 0 -fa on -t 1 -tb 1
```

Check for an NMSE failure before the fix and one pass with zero skips after it.
For 64 tokens followed by 2, 16 or 32 more, the last logits must agree within NMSE `5e-5` between microbatch sizes 128 and 64.
A skipped case also exits successfully, so check the counts.

## Synthetic traces

Use synthetic inputs only. Before serving real requests, run `unset LLAMA_MOE_CACHE_TRACE LLAMA_MOE_CACHE_COST_TRACE`.
The trace records expert selections. The `synthetic` setting cannot verify the input source.
Use fresh paths in a private directory (0700) and keep both files in each pair private (0600).

Both test modes on 0569 write MCT1 and an adjacent MCOST2 `.cost` file.
Run from the repository root with `test-moe-cost` already built.

```sh
python3 -IB -m unittest discover -s tests/s1 -p 'test_moe_*trace.py'
(
    set -eu
    umask 077
    dir=$(mktemp -d)
    build/bin/test-moe-cost --synthetic-trace "$dir/single.mct"
    python3 -IB tests/s1/moe_multi_trace.py "$dir/single.mct"
    build/bin/test-moe-cost --multi-trace "$dir/multi.mct"
    python3 -IB tests/s1/moe_multi_trace.py "$dir/multi.mct"
)
```

For a synthetic 0567 pair with an MCOST1 sidecar, run `python3 -IB tests/s1/moe_cost_trace.py "$legacy_mct"`.
If that trace has no eviction proposals, `python3 -IB tests/s1/moe_multi_trace.py --legacy-observe "$legacy_mct"` also evaluates 0569 on the recorded route.

## Mapped bank uploads

Use the [Linux Vulkan direct read](DEEPSEEK41.md#linux-vulkan-direct-reads) setup with a single RADV GPU (`1002:1586`), fixed banks and zero CPU share.
Set `LLAMA_MOE_CACHE_DIRECT_IO=1`, `LLAMA_MOE_CACHE_DIRECT_HOST=1`, `LLAMA_MOE_CACHE_IN_GRAPH=0`, `LLAMA_MOE_CACHE_WARMUP=0` and `LLAMA_MOE_CACHE_COST=off`. Unset both trace variables.
The eight workers still read into CPU memory. The scheduler waits for the previous GPU work and writes each completed piece into host-visible, coherent bank memory before submitting the next split.
Only fixed bank fills in the host lookup use this path. Other uploads keep their original synchronization.

Compare separate processes with the setting unset and set to `1`. Record each bank's Vulkan memory flags.
Require `UMA upload enabled=1`, positive `pieces`, positive `bytes` equal to `direct_bytes`, `rejected_batches=0` and no read failure or mmap fallback.
The counters report useful bytes. [0580](#direct-read-observations) measures aligned reads separately.
A rejected batch counts one nonempty host fill that could not use this path for every piece. Unsupported configurations keep the original uploads.
Compare hit and miss counts, token IDs and logits on identical synthetic inputs before timing real requests. The earlier 1214 timings do not cover 0581.

## Vulkan buffer placement on RADV

Leave `GGML_VK_STRICT_UMA_HEAP_SPLIT` and [its alias](DEEPSEEK41.md#vulkan-option-names) unset for ordinary operation.
**Use a disposable process for this diagnostic.**
The first Vulkan device buffer request reads the variable once. Only `1` enables it.
A different value, even `0` or the empty string, causes `denied=option` and exits the process.
The [allocator](../../ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp) handles diagnostic failures
with `std::_Exit(3)`. This skips destructors and exit handlers throughout the process.

Use one visible integrated AMD device at index 0, PCI ID `1002:1586`, Mesa RADV, UMA and buffer device addresses.
Unset `GGML_VK_PREFER_HOST_MEMORY`, `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM`, `GGML_VK_ALLOW_SYSMEM_FALLBACK`,
`GGML_VK_ENABLE_MEMORY_PRIORITY` and `GGML_VK_KEEPALIVE`. Any one of them conflicts even if set to `0`.

| Requested device buffer size on 0592 | Required Vulkan memory | Heap |
| --- | --- | --- |
| Up to and including 2 GiB | Flags 14, host visible, coherent and cached | Nonlocal |
| Above 2 GiB, including large model chunks | Flags 7, device local, host visible and coherent | Heap 1, device local |

The first eligible type must satisfy the buffer's memory mask. Allocation gets one attempt.
For every nonempty buffer check stderr for consecutive `vk_uma_heap_split n=` lines with `bda=1 map=1`.
The compatibility alias keeps `s1_gtt n=` for existing controllers.
The process limit is 4,096 records. The rule covers device buffers including weights, KV and work space.
Host buffers, imports, staging and driver-private allocations have separate paths.
Check total live memory independently. Summing advertised heaps on an integrated GPU can double-count shared capacity.
See the [controlled test](DEEPSEEK41.md#vulkan-placement-on-1214) for a measured configuration.

## Direct read observations

Use only for an isolated diagnostic with one Linux Vulkan reader, fixed banks, CPU staging (0577)
and `LLAMA_MOE_CACHE_COST=off`. Unset both trace variables. The default worker makes no observation calls.
The [producer](../../src/llama-moe-pread.h) records the calling thread, monotonic times, byte count, return
value and error for each `pread`, including retries. Version 1 omits filenames, offsets, addresses, tokens and expert IDs.
Timing and read sizes can still reveal workload patterns. Keep the mapping private and discard it after analysis.

The controller creates a fresh zeroed `memfd` with sealing enabled (1,314,816 bytes for version 1). Reserve its storage,
set mode 0600 and apply exactly `F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL`. Pass the open read/write
descriptor to the child and set the variable to its decimal number (at least 3). The controller retains its
own handle. Require one file per reader and check PID and TIDs in the producer's namespace.

Version 1 uses little-endian fields. Format strings below follow Python's `struct` notation.

| Byte position | Format | Fields |
| --- | --- | --- |
| 0 | `<8I` | State (1 claimed, 2 ready, 3 joined), version 1, PID, 8 workers, 4096 records per worker, 40 bytes per record, registered workers, 4096 header bytes |
| `64 + 64*i` | `<IIQ` | Worker TID, fault, latest stamp for worker `i` (0 through 7) |
| `4096 + 40*(4096*i + (n-1)%4096)` | `<QQQIiII` | Stamp, start and end in `CLOCK_MONOTONIC` nanoseconds, requested bytes, signed return value, errno on failure or zero, reserved zero |

Each worker numbers calls from 1. Stamp `2*n-1` publishes a start and `2*n` publishes its result.
Zero means empty or changing. Use acquire loads, verify the expected stamp before and after copying,
and reject gaps, overwritten records, incomplete results and any worker fault. Capture records before wrap
if a complete history is needed. A start alone cannot prove progress. The interval includes scheduling delays.
This diagnostic does not change read retries, fallback, or any device or process watchdog.

### Version 2 file boundaries

Set `LLAMA_MOE_CACHE_PREAD_VERSION=2` only with a private 2,363,392-byte mapping and a matching reader.
This option exposes the file identity, size and aligned offset for a read crossing EOF. No path is recorded.
Keep the version 1 seals, header layout, lane and event positions. The version field is 2.
Read the additional `<4Q` entry at `1314816 + 32*(4096*i + (n-1)%4096)` under the same event stamp.
Check both records for changes and require a complete stamp, no fault and zero error.

- Ordinary calls, including a request ending exactly at EOF, have zero in the last event field and four zeros in the additional entry. Require the full requested count.
- For an aligned request extending past EOF, the last event field gives the required bytes for this call. The entry gives `st_dev`, `st_ino`, `st_size` and the aligned file offset. The producer checks the open direct descriptor, mapped range and exact end of the useful data before `pread`.
- Match the three file fields to the trusted input and verify the offset against its tensor layout. Require `returned == required == size - offset`, with `0 < required < requested` and less than one alignment unit missing. Reject every other short read. Count actual returns and aligned requests separately.

The standalone test uses anonymous inputs to check the event contract. It does not measure storage or Vulkan performance.

Run the [standalone test](../../tests/test-moe-pread.cpp) from the source root with a Linux C++17 compiler.

```sh
(
    set -eu
    work=$(mktemp -d)
    g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread -Isrc tests/test-moe-pread.cpp -o "$work/test-moe-pread"
    "$work/test-moe-pread"
)
```
