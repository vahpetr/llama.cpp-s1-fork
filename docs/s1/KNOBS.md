# S1 experimental settings

See the [patch list](PATCHES.md) for scope and validation. All additions are opt-in.

| Patch | Setting | Default | Use |
| --- | --- | --- | --- |
| 0565 | `--s1-engram` | off | Only for `test-llama-archs -a deepseek41 -o <dir>`. |
| 0566 | `LLAMA_MOE_CACHE_BANK_BYTES` | `0` | Positive decimal bytes limit each bank tensor. The device must report a tensor limit. `--moe-cache-mib` sets the total budget. |
