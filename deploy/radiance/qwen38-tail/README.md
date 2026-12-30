# Qwen3.8 prefix checkpoint experiment

This **laboratory-only** patch targets [Radiance 2.14.0, ABI 54](https://git.stilldeadco.de/radiance/radiance-ro/src/commit/9de96b5faed138c869a36611e8f269d229454c4c).
It is a scheduler experiment for an isolated process. The default profile and the packaged application do not require it. The [license](LICENSE) and [notices](NOTICE) are from Deadcode and the Radiance contributors. Include both files with derivatives.

## What changes

In this Qwen3.8 configuration, one KV block spans four tokens, the state scan uses 64 rows, and regular checkpoints are 256 tokens apart. At the end of prefill the scheduler can already save an additional snapshot inside the final step. [fine-tail.patch](fine-tail.patch) and [fine_tail.h](fine_tail.h) move this existing history snapshot to a closer complete KV block, only when all guards match. They leave the MTP drafter, attention kernels, chunk geometry and checkpoint count unchanged.

For a 2,432-token request whose last seven tokens are the generation suffix, the history boundary is 2,425. A 64-token grid selects token 2,368. A four-token grid can select 2,424, leaving eight tokens to prefill on an exact repeat. The original request still performs its full prefill. The next request must match the cached prefix and restore a committed state before it can skip any work. The server computes fresh logits and generates every output token.

The candidate requires a 48-layer `qwen4exp` model, TP 1, one sequence, i8 KV, 1,048,576 context, a 1,024-token batch, step prefill span 4, two nearest-resume checkpoints, and fixed coupled token verification with five serial draft tokens. Other users of the binary must check their actual model and image identities independently. The intended RAD1 checkpoint has SHA-256 `9de65002f36036fa10475b4e9634ec19a219b1f67f2fcacc31f394f81f6bb611`.

The finer state is eligible only for a matching final, unsplit text prefill. Longer branches or incompatible requests search again for a committed, earlier checkpoint or recompute. A second lookup can affect replacement order and lookup counters. Checkpoint arithmetic and a changed split within a step can alter logits. A successful timing run alone cannot establish answer equivalence.

## Build both binaries and run the host tests

Use Linux with a merged `/usr`, bubblewrap with user namespaces, Python, GNU patch, git, g++ and a local ROCm SDK for gfx1151. Prepare `checkout`, `ROCM_PATH` and `work/sdk` with the [existing FFmpeg SDK instructions](https://github.com/vahpetr/llama.cpp-s1-fork/blob/c3d4259d7a409014c3e9f660e647815e3e2d5052/deploy/radiance/port/README.md).
Set `dir` to this directory. The two commands below have no GPU or network access inside their build sandboxes. Neither needs the model.

```bash
bash "$dir/yarn.sh" "$checkout"
bash "$dir/build.sh" "$checkout" "$ROCM_PATH" \
  "$(dirname "$(command -v cmake)")" "$(dirname "$(command -v ninja)")" "$work/sdk"
```

The build pins commit `9de96b5faed138c869a36611e8f269d229454c4c`. Before applying the patch it restores two empty diff context markers and verifies SHA-256 `03e4933ff5ed724f1bb9bf3991dde858f03648bd93dfaea194e90d60db8b32c4`.
It produces `control` and `candidate` under the printed `output=` directory. Only the compile-time value of `RAD_Q38_FINE_TAIL` differs between the two builds. The control explicitly disables the new path. Both include the same marker instrumentation. The measured executable digests depend on the exact toolchain.

| Executable | Measured SHA-256 |
| --- | --- |
| control | `d60e94898f9fa5ad78c1607c8e335582bdaabce98ba1090f0a873de4602da4c6` |
| candidate | `56935b818b1d763788cb4e425ec718bb7b67ead1c2696612f5661f8b16692893` |

The build runs [scheduler tests](test_tail.cpp) and [cache tests](test_cache.cpp) for both binaries. They cover shape and profile rejection, boundary arithmetic, the final logit row, cancellation, changed histories, uncommitted slots and invalidation. The independent [YaRN calculation](test_yarn.cpp) compares native and static factor-four RoPE using the actual architecture header at identical positions. Neither binary changes YaRN.

## Interpretation

On identical isolated servers verify `Q38_FINE_TAIL mode=0` or `mode=1`, then require both `save pos=` and `restore pos=` records for a finer hit. Compare cold and repeated requests, continuations and edited histories with fresh runs. Record actual cached and newly processed tokens, time to first content, full wall time, token and answer hashes, tool behavior and logits where exposed. A shorter first-token interval with changed outputs is a trade-off. This patch supplies no automatic deployment, tag, or service switch.
