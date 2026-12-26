# S1 experimental settings

See the [patch list](PATCHES.md) for scope and validation. All additions are opt-in.

| Patch | Setting | Default | Use |
| --- | --- | --- | --- |
| 0565 | `--s1-engram` | off | Only for `test-llama-archs -a deepseek41 -o <dir>`. |
| 0566 | `LLAMA_MOE_CACHE_BANK_BYTES` | `0` | Positive decimal bytes limit each bank tensor. The device must report a tensor limit. `--moe-cache-mib` sets the total budget. |
| 0567 | `LLAMA_MOE_CACHE_COST`, `LLAMA_MOE_CACHE_COST_TRACE` | `off`, unset | `shadow` retains ClassLRU and `active` can replace victims. Both need fixed banks, `LLAMA_MOE_CACHE_IN_GRAPH=0`, zero CPU share and one eligible direct reader. For synthetic data only, set the trace mode to `synthetic`, `LLAMA_MOE_CACHE_WARMUP=0` and `LLAMA_MOE_CACHE_TRACE` to a new path. This creates a `.cost` sidecar. |
| 0569 | `LLAMA_MOE_CACHE_COST` | `off` | Extends 0567 without a new switch. Larger miss sets and multi-token lookups retain ClassLRU. Synthetic `.cost` files now use `MCOST2`. |
