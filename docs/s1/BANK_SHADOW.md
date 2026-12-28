# Comparing fixed expert banks on one sequence of lookups

This optional diagnostic reuses the already synchronized selection in the
[host callback](../../src/llama-moe-cache.cpp). The normal upload and slot-map
update run first. Four private CPU simulations each run
[the bank planner](../../src/llama-moe-banks.h) and maintain their own
[ClassLRU](../../src/llama-moe-lru.h) lists, clocks and maps across both requests.
Only the live cache owns expert storage. The simulations never fetch weights,
read another device tensor or supply destinations to the live cache.

## Scope

Leave `LLAMA_MOE_CACHE_SHADOW_BANKS` unset for ordinary execution.
Set it to exactly `1` only with the [controlled direct reader](DRAIN.md).
The inherited control socket, version 2 read journal and all 0584 conditions
still apply. Keep both trace settings unset. Use one DeepSeek 4.1 context
with 40 physical layers, 384 experts, six choices per token and three
projections of 5,068,800, 5,068,800 and 6,266,880 bytes per expert.
Use a 4,095 MiB tensor limit, no extra scale rows, and a live bank budget of
16, 32, 48 or 64 GiB. Unsupported configurations can fail during initialization.
A memory-fit pass does not create simulated banks.

The controller must independently confirm the request boundaries. Expect one
two-token capability check, one prefill of 8 to 32 tokens, eight single-token
decode steps, then the same prefill length and eight more decode steps.
Each of the 19 batches visits all 40 layers once in order, for 760 callbacks.
The diagnostic checks shapes. The caller must separately establish identical
inputs, no prefix reuse, correct output and successful cleanup.

## Aggregate record

At context teardown the usual logger receives one `llama_moe_cache: shadow_banks `
line. Require the complete JSON object, version `v=1`. A missing line, duplicate
line or `invalid` means there is no usable report. The live budget's simulation
must match the hit count and every ordered fill pair on each callback. The
cumulative hit count, miss count and useful direct bytes must also agree with
the live totals. Discard reports from failed or incomplete runs.

* `pp` is the observed prefill length. `actual` is the live aggregate.
  `projected` contains four simulations in ascending budget order.
* A budget record is `[GiB, groups]`. Each group, in placement order, is
  `[layer_count, slots, startup, prefill, decode, repeat_prefill, repeat_decode]`.
* Each phase is `[hits, first, reload, useful_bytes, hit_rate_ppm, runs]`.
  One lookup counts each distinct expert once per layer and batch. A fill
  counts as `first` only on the first load of that physical layer and expert
  in this context. Later fills after eviction count as `reload`.
  Hits + first + reload is the denominator. The hit rate in parts per million
  rounds down. Sum counts before deriving a combined rate.
* Useful bytes equal `(first + reload) * 16404480`. A run joins fills when
  both expert numbers and destination slots are consecutive. The three
  projections use the same runs. Physical read requests, sector padding,
  EOF returns and process I/O require the separate read journal.

No routing IDs or per-lookup records are logged. The simulations consume
CPU time and about 4 MiB of metadata at this geometry. Their projections
assume the observed routing decisions throughout. They cannot establish
available memory, wall time or output equivalence for a different live
configuration. The diagnostic changes timing and may affect admission.

## Synthetic test

```sh
cmake -S . -B build-shadow -DLLAMA_BUILD_TESTS=ON -DGGML_VULKAN=OFF -DGGML_CUDA=OFF
cmake --build build-shadow --target test-moe-shadow -j1
ctest --test-dir build-shadow -R '^test-moe-shadow$' --output-on-failure
```

[The test](../../tests/test-moe-shadow.cpp) uses synthetic choices and no
model. It checks every field against a closed-form constant or FIFO case.
The streaming case revisits the first six experts after 18 disjoint rounds.
Only two five-layer groups at 64 GiB retain those rows, giving 60 final hits.
Changed selections, incorrect slot assignments, incomplete sequences and
incorrect byte totals invalidate the report.
