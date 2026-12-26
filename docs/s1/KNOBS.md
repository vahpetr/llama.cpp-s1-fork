# S1 experimental settings

See the [patch list](PATCHES.md) for scope and validation. The settings below are opt-in.

| Patch | Setting | Default | Use |
| --- | --- | --- | --- |
| 0565 | `--s1-engram` | off | Only for `test-llama-archs -a deepseek41 -o <dir>`. |
| 0566 | `LLAMA_MOE_CACHE_BANK_BYTES` | `0` | Positive decimal bytes limit each bank tensor. The device must report a tensor limit. `--moe-cache-mib` sets the total budget. |
| 0567 | `LLAMA_MOE_CACHE_COST`, `LLAMA_MOE_CACHE_COST_TRACE` | `off`, unset | `shadow` retains ClassLRU and `active` can replace victims. Both need fixed banks, `LLAMA_MOE_CACHE_IN_GRAPH=0`, zero CPU share and one eligible direct reader. For synthetic data only, set the trace mode to `synthetic`, `LLAMA_MOE_CACHE_WARMUP=0` and `LLAMA_MOE_CACHE_TRACE` to a new path. This creates a `.cost` sidecar. |
| 0569 | `LLAMA_MOE_CACHE_COST` | `off` | Extends 0567 without a new switch. Larger miss sets and multi-token lookups retain ClassLRU. Synthetic `.cost` files now use `MCOST2`. |
| #34914 | `--s1-skipped-rows` | off | Export a seven-layer fixture with `test-llama-archs -a deepseek41 -o <dir>`. Incompatible with `--s1-engram` and `--kv-shift`. The runtime fix has no switch. |
| 0567 / 0569 | `test-moe-cost --synthetic-trace`, `--multi-trace` | off | [Check synthetic cache decisions](#synthetic-traces) with Python 3.10+ on Linux. |
| 0577 | `LLAMA_MOE_CACHE_DIRECT_HOST` | unset | Only `1` selects an aligned CPU read buffer for an eligible Linux Vulkan direct reader with fixed banks. The option leaves direct I/O selection unchanged. See [validation and cost](DEEPSEEK41.md#linux-vulkan-direct-reads). |
| 0578 | `GGML_VK_S1_FA_SCALAR` | unset | Only `1` requests scalar Flash Attention for [masked D512 on RADV](DEEPSEEK41.md#masked-vulkan-attention). Set it before starting the process. Vulkan reads it once on first use of Flash Attention. |

## Skipped rows

The default DeepSeek 4.1 export and `--s1-engram` each produce six layers.
Use a fresh directory for the seven-layer export because all three write `deepseek41-moe.gguf`.
Generate it once with the test commit, then run the context test with each CPU build.

```sh
fixture=$(mktemp -d)
build/bin/test-llama-archs -a deepseek41 -s 1 --s1-skipped-rows -o "$fixture"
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
