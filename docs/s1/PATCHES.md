# S1 experiments for DeepSeek 4.1

Upstream [a08d6ab72](https://github.com/ggml-org/llama.cpp/commit/a08d6ab729313aececdd998b2c803edce9600b87) supplies the model implementation.
These changes are isolated from the v80 release line. See [settings](KNOBS.md).
DIAG covers tests, documentation and opt-in diagnostics. Changes to model arithmetic or cache policy retain the conservative LOSSY classification.
Passing a repeatability test on one input cannot establish general numerical equivalence.
The source checks for 0565 through 0569 compare each import against the original patch series on this base, ignoring only the tag comments and these two documents.

## Vulkan placement diagnostics

Here DIAG includes opt-in runtime checks for the read journal, drain protocol and Vulkan memory placement.
The placement checks change device memory selection. Leave the [setting](KNOBS.md#vulkan-buffer-placement-on-radv) unset for the ordinary allocator.

| Patch | Class | Change | Evidence |
| --- | --- | --- | --- |
| 0591 `[TAG_VK_S1_STRICT_GTT]` | DIAG | Require mapped nonlocal buffers, including large allocations. | Separate RADV probes selected flags 14 at 60 and 120 MiB and flags 6 at 3,753,861,120 bytes. The 64 GiB cache exceeds that heap. |
| 0592 `[TAG_VK_S1_GTT_SPLIT]` | DIAG | Keep the cached nonlocal rule through 2 GiB and require local heap 1 above it. | The same probes selected flags 14, 14 and 7. Both modes passed 1,024 FP32 additions. |
| 0594 `[TAG_DSV41_GTT_NOTES]` | DIAG | Document the [placement checks on 1214](DEEPSEEK41.md#vulkan-placement-on-1214). | Each process served two requests of 136 evaluated positions apiece. |

## Model, cache and reader changes

| Patch | Class | Change | Evidence |
| --- | --- | --- | --- |
| 0565 `[TAG_DSV41_ENGRAM_FIXTURE]` | DIAG | Export a synthetic six-layer Engram GGUF. | Export and CPU baseline passed. |
| 0566 `[TAG_MOE_BANK_PLACEMENT]` | LOSSY | Split fixed banks using the Vulkan tensor limit and cache budget. | `test-moe-banks` passed. The 16 GiB 1214 test used two groups of 20 layers. |
| 0567 `[TAG_MOE_CACHE_COST]` | LOSSY | Compare one eviction candidate with a nearby alternative. | `test-moe-cost` and single-victim trace replay passed. |
| 0569 `[TAG_MOE_MULTI_VICTIM]` | LOSSY | Plan one to eight misses in a full bank for a single token. | Multi-victim `test-moe-cost` and synthetic trace replay passed. |
| [#34914](https://github.com/ggml-org/llama.cpp/pull/34914) `[TAG_UP34914]` | DIAG | Add the `skipped_rows` case and opt in to a seven-layer fixture. Both existing six-layer fixtures skip this case. | The seven-layer fixture reproduced the original CPU failure. |
| #34914 `[TAG_UP34914]` | LOSSY | In a separate commit, discard cached attention masks whenever the window mask changes. | All nine [CPU comparisons](DEEPSEEK41.md#linux-cpu-checks) passed after the change. |
| 0567 / 0569 `[TAG_MOE_TRACE_CHECK]` | DIAG | [Replay synthetic traces](KNOBS.md#synthetic-traces) and check recorded decisions against prior observations. | 13 Python tests passed on synthetic inputs. |
| 0577 `[TAG_MOE_DIRECT_HOST]` | LOSSY | [Stage direct reads in CPU memory](DEEPSEEK41.md#linux-vulkan-direct-reads) for fixed Vulkan banks on Linux. | Aligned CPU staging avoided the observed `EFAULT`. Synthetic RADV `off` and `shadow` matched. Direct reads completed on 1214 with `off`. |
| 0578 `[TAG_VK_S1_FA_SCALAR]` | LOSSY | [Select scalar Vulkan attention](DEEPSEEK41.md#masked-vulkan-attention) for one masked D512 shape on RADV. | On Radeon 8060S, the masked-zero regression dropped from 477 changed outputs to zero. Eight-query output stayed identical. |
| 0579 `[TAG_DSV41_VALIDATION]` | DIAG | Document the [1214 repeatability test](DEEPSEEK41.md#1214-repeatability-test). | Nine chosen and top IDs and their F32 log probabilities repeated exactly. Log probabilities differ across modes. |
| 0580 `[TAG_MOE_PREAD]` | DIAG | Optional [per-worker direct read observations](KNOBS.md#direct-read-observations) in a controller-owned Linux memfd. | Standalone CPU checks cover descriptor validation, eight concurrent writers, short reads, interrupted calls, errors and ring wrap. |
| 0581 `[TAG_MOE_UMA_UPLOAD]` | LOSSY | [Write staged expert bytes to mapped banks](KNOBS.md#mapped-bank-uploads) on one Linux RADV device. | `test-moe-cost` covers profile, range and slot checks. [1214 with eight input tokens](DEEPSEEK41.md#mapped-uploads-on-1214) matched the control on all nine chosen and top IDs and their F32 log probabilities. |
| 0582 `[TAG_MOE_PREAD_EOF]` | DIAG | [Record an aligned read crossing EOF](KNOBS.md#version-2-file-boundaries) before the call. Version 1 remains the default. | CPU checks cover both layouts, 384 and 416 bytes of padding beyond EOF, short returns and slot reuse. [Four reads on 1214](DEEPSEEK41.md#mapped-uploads-on-1214) ended exactly at EOF with 384 bytes of padding beyond it. |
| 0583 `[TAG_DSV41_UMA_RESULTS]` | DIAG | Document the [1214 upload comparison](DEEPSEEK41.md#mapped-uploads-on-1214). | One pair with eight input tokens. |
| 0584 `[TAG_MOE_DRAIN]` | DIAG | [Pause direct read issuance](DRAIN.md) during a bounded check by a trusted local controller. | [Two 1214 trials](#direct-read-checks-on-1214) produced one repeatable result and one refusal. |
| 0585 `[TAG_DSV41_KV_CPU]` | LOSSY | [Store NVFP4 keys and MXFP4 index rows](KV_CPU.md) on CPU. | Packed and quantize/dequantize (QDQ) matched exactly on the D64 fixtures. The default F16 path gave different logits. |
| 0586 `[TAG_DSV41_KV_D512]` | DIAG | Extend the [synthetic CPU check](KV_CPU.md#synthetic-graph-check) to D512. | On each synthetic fixture, packed and QDQ matched on all 2,304 logits and selected rows. The 75 tokens fit inside the 128-token D512 window. |
| 0587 `[TAG_DSV41_KV_SHADER]` | DIAG | Check [standalone software Vulkan kernels](KV_SHADER.md) for packing, scoring, ranking and gathering. | Mesa llvmpipe passed 24 positive cases and 76 expected rejections. |
| 0588 `[TAG_DSV41_KV_GGML]` | DIAG | Chain the four kernels in [GGML on Lavapipe](KV_SHADER.md#optional-ggml-graph-test-on-lavapipe). | [Experiment 47](KV_SHADER.md#recorded-software-checks) ended with controller exit 3. A separate offline review confirmed the program's 108 case results. |
| 0589 `[TAG_MOE_SHADOW_BANKS]` | DIAG | [Simulate four bank budgets](BANK_SHADOW.md) from the live selections. | Synthetic CPU tests cover mixed hits and misses, evictions, report consistency and invalid inputs. No live budget comparison has used this diagnostic. |
| 0598 `[TAG_MOE_RETENTION]` | LOSSY | [Select or compare retention policies](MOE_POLICY.md) in the fixed 64 GiB host profile. | Synthetic CPU cases cover eviction order, ordered fills, complete PP4096 and two PP128 requests. |

Both #34914 commits derive from [HamsterPark's change](https://github.com/ggml-org/llama.cpp/commit/70fc483d422355e875e0b4e44609d9768eb9c83d).
The first commit keeps the original runtime for comparison. The second changes only `src/models/deepseek41.cpp`.
Run the [same test](KNOBS.md#skipped-rows) on both commits with one generated GGUF.

## Direct read checks on 1214

These are individual diagnostic runs of [0584](https://github.com/vahpetr/llama.cpp-s1-fork/commit/e821ec2ca72284b78fd76ae3250951dc59462d44) on a Radeon 8060S with fixed expert banks, CPU staging and a version 2 read journal.
The [controller](DRAIN.md) had 25 ms from the start of the initial scan through publication of the check record. This included two independent clean scans after ACK and receipt of RESUMED.
All experiments from 0585 onward were absent from this build.

* **Experiment 49, 16 GiB.** The server processed the same 16 input IDs twice with prefix reuse disabled and generated nine tokens each time. The chosen IDs, top IDs and both F32 log probabilities matched exactly across requests. All 26 pauses passed the controller checks. The eight readers completed 31,506 calls for 58,044,203,520 bytes including alignment. This checks repeatability on one input without an external accuracy reference.
* **Experiment 50, 32 GiB.** After 13 successful resumptions, the second task scan following ACK 14 failed with `FileNotFoundError`. The controller cancelled the trial. The first request returned HTTP 500 and there was no repeat. The missing scan prevents a conclusion about that wait or a speed comparison with 16 GiB.

Neither run measured the projected group totals introduced by 0589. Those projections assume that the routing decisions stay fixed across budgets.
