# Comparing expert retention on a fixed route

For an unchanged expert layout, how many loads does a longer memory of
expert use avoid? This opt-in experiment compares four eviction policies.
It changes no model tensor, token, router, weight format, or shader.
Cache replacement can change destinations and timing. Require an independent
numerical comparison before interpreting performance.

## Controls

Leave both variables unset for ordinary execution. Use the same guarded
Linux Vulkan [direct reader](DRAIN.md) as the [bank diagnostic](BANK_SHADOW.md).
The controller supplies its drain socket and version 2 read journal.
Require fixed banks, host lookups, no warmup, aligned CPU staging, direct
reads, zero CPU share and cost mode off. Leave both traces, mapped uploads
and `LLAMA_MOE_CACHE_SHADOW_BANKS` unset.

Use a single DeepSeek 4.1 context with 40 physical layers, 384 experts,
six choices per token and three projections of 5,068,800, 5,068,800 and
6,266,880 bytes per expert. The budget is 64 GiB and the tensor limit is
4,095 MiB. Seven banks hold 598, 598, 598, 597, 597, 597 and 597 experts.

* `LLAMA_MOE_CACHE_RETENTION` chooses the live policy. Unset and `128`
  use the original ClassLRU update. `512` and `1024` set the half-life in
  tokens. `lru` puts all slots in the same list. Hits move in order of
  first occurrence, then misses fill in expert order. No selected slot
  can be evicted during the batch.
* `LLAMA_MOE_CACHE_SHADOW_POLICY` enables four independent simulations.
  Its value is the prompt length followed by `x1` or `x2`. Lengths 8, 16,
  32, 64 and 128 support both counts. Lengths 256, 512, 1024, 1536, 2048,
  3072 and 4096 support one request. Examples are `128x2` and `4096x1`.
  Unset it when timing either live policy.

Frequency counts each distinct expert once per layer and batch. On a
use after d tokens, the previous count is multiplied by 2 raised to
−d/half-life, then incremented by one. The layer clock advances by the
batch length. A 128-token half-life covers four full batches at ubatch
32. All frequency modes retain the eight original classes and victim
rule. They preserve the selection order, protect all selected experts
and retain history across eviction. The original host update and device
tables remain unchanged.

## Guarded capture

Require one `llama_moe_cache: retention=<policy> audit=<0 or 1>` record
at startup when either setting is present. With the audit enabled,
require one complete `llama_moe_cache: shadow_policy ` JSON record at
shutdown. Reject duplicates, `invalid`, an incomplete context, any
failure of the read journal or the controller, or a failed release.

The audit checks a two-token startup batch, full 32-token prefill batches
(or a single shorter batch), and eight single-token decode batches per
request. There are 40 callbacks in fixed layer order per batch. For 128x2
this gives 1,000 callbacks. For 4096x1 this gives 5,480. Require identical
input on a repeat, prefix reuse disabled and nine selected output tokens
per request. The client must check those boundaries and the answers.

The report has version `v=2`, fields `pp`, `requests`, `active`, `calls`,
`cpu_ns`, `max_cpu_ns`, `actual` and `projected`. The two CPU fields measure
the sum and maximum of per-callback observer time on the calling thread.
They exclude the live plan, I/O, GPU waiting, setup and final formatting.
`actual` has three rows for startup, prefill and decode. A second request
adds two rows for its prefill and decode. Each of the four policy keys in
`projected` contains the same row format.

Each row contains hits, first loads, reloads, useful bytes, and contiguous
runs, in that order. A first load counts a physical layer and expert once
per context. One fill is 16,404,480 useful bytes. A run joins fills with
consecutive expert numbers and consecutive destination slots. Count device
transfers, aligned reads, short reads and process I/O separately. No routing
IDs are stored in the report. The live policy's simulation must match every
ordered fill and hit count. All simulations see the same synchronized
selection. They neither read weights nor supply destinations to the model.

Compare audited predictions with separate control and candidate executions
of the same binary with audit off. Use the same hardware, software, settings,
input and KV format. Check chosen IDs, top IDs and both F32 log probabilities
at every output position. Report each timing with the measured logical
and aligned bytes and process read count. A simulation estimates fills on
one route and cannot determine the speedup or quality on another prompt.

## Synthetic regression

On Linux, build the test with `LLAMA_BUILD_TESTS=ON`.

```sh
cmake --build build -j1 --target test-moe-policy test-moe-shadow test-moe-banks test-moe-cost
ctest --test-dir build --output-on-failure --no-tests=error -R '^test-moe-(policy|shadow|banks|cost)$'
```

[The test](../../tests/test-moe-policy.cpp) compares unmodified ClassLRU
and explicit 128 after every batch, including CRF bits, map contents,
clocks and list order. It checks a short known eviction sequence for each
policy, compares full-layer reference plans with local-layer simulations
and injects malformed inputs and incomplete reports. The synthetic choices
do not represent a production workload.
