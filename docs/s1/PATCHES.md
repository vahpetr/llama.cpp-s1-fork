# S1 experiments for DeepSeek 4.1

Upstream [a08d6ab72](https://github.com/ggml-org/llama.cpp/commit/a08d6ab729313aececdd998b2c803edce9600b87) supplies the model implementation.
These changes are isolated from the v80 release line. See [settings](KNOBS.md).
DIAG covers tests. Runtime changes carry the conservative LOSSY review gate until model replay can establish their class.
The source checks for 0565 through 0569 compare each import against the original patch series on this base, ignoring only the tag comments and these two documents.

| Patch | Class | Change | Evidence at import |
| --- | --- | --- | --- |
| 0565 `[TAG_DSV41_ENGRAM_FIXTURE]` | DIAG | Export a synthetic six-layer Engram GGUF. | Source matches. Fixture export pending. |
| 0566 `[TAG_MOE_BANK_PLACEMENT]` | LOSSY | Split fixed banks using the Vulkan tensor limit and cache budget. | Source matches. `test-moe-banks` and Vulkan checks pending. |
| 0567 `[TAG_MOE_CACHE_COST]` | LOSSY | Compare one eviction candidate with a nearby alternative. | Source matches. `test-moe-cost` and direct I/O replay pending. |
| 0569 `[TAG_MOE_MULTI_VICTIM]` | LOSSY | Plan one to eight misses in a full bank for a single token. | Source matches. Multi-victim `test-moe-cost` and replay pending. |
| [#34914](https://github.com/ggml-org/llama.cpp/pull/34914) `[TAG_UP34914]` | DIAG | Add the `skipped_rows` case and opt in to a seven-layer fixture. Both existing six-layer fixtures skip this case. | Synthetic CPU comparison pending. |
| #34914 `[TAG_UP34914]` | LOSSY | In a separate commit, discard cached attention masks whenever the window mask changes. | Logits can change on affected prompts. Real-model replay pending. |
| 0567 / 0569 `[TAG_MOE_TRACE_CHECK]` | DIAG | [Replay synthetic traces](KNOBS.md#synthetic-traces) and check recorded decisions against prior observations. | 13 Python tests passed on synthetic inputs. |
| 0577 `[TAG_MOE_DIRECT_HOST]` | LOSSY | [Stage direct reads in CPU memory](DEEPSEEK41.md#linux-vulkan-direct-reads) for fixed Vulkan banks on Linux. Report failed pread calls and a zero-byte fallback. | Four synthetic reads reproduced EFAULT with a mapped Vulkan buffer and passed in aligned CPU memory. Selector and range tests passed. End-to-end replay pending. |
| 0578 `[TAG_VK_S1_FA_SCALAR]` | LOSSY | [Select scalar Vulkan attention](DEEPSEEK41.md#masked-vulkan-attention) for one masked D512 shape on RADV. Add a manual ggml regression test. | On `1f207dd81`, changing the sign of masked zeros changed 477 of 32768 outputs for one query. Eight queries passed. Targeted replay pending. |

Both #34914 commits derive from [HamsterPark's change](https://github.com/ggml-org/llama.cpp/commit/70fc483d422355e875e0b4e44609d9768eb9c83d).
The first commit keeps the original runtime for comparison. The second changes only `src/models/deepseek41.cpp`.
Run the [same test](KNOBS.md#skipped-rows) on both commits with one generated GGUF.
