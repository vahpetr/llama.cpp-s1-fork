# Pausing direct expert reads

0584 is an opt-in Linux x86-64 diagnostic for one inference context.
The default reader has no broker or extra worker calls.
Use a private unnamed `AF_UNIX/SOCK_SEQPACKET` pair owned by the same UID.
Pass one connected endpoint as the decimal `LLAMA_MOE_CACHE_DRAIN_FD` (at least 3).
Keep the controller end open until shutdown. Use a separate [version 2 journal](KNOBS.md#version-2-file-boundaries).
The controller and server need the same monotonic time scale and a verified PID mapping.

Require fixed banks, one Vulkan device, CPU share zero, `LLAMA_MOE_CACHE_DIRECT_IO=1`,
`LLAMA_MOE_CACHE_DIRECT_HOST=1`, `LLAMA_MOE_CACHE_IN_GRAPH=0`, `LLAMA_MOE_CACHE_WARMUP=0`,
`LLAMA_MOE_CACHE_COST=off` and direct mappings for all cached groups.
Leave `LLAMA_MOE_CACHE_TRACE`, `LLAMA_MOE_CACHE_COST_TRACE` and `LLAMA_MOE_CACHE_UMA_UPLOAD` unset.

## Protocol

Each message contains 24 little-endian unsigned 64-bit words (192 bytes, no ancillary data).
Word 0 is `0x5331445241494e01`, word 1 is the operation, word 2 is a fresh nonzero cookie from HELLO.
Use zero for every unspecified word. Ranges below are inclusive and zero-based.
All times are `CLOCK_MONOTONIC` nanoseconds.

| Operation | Sender | Additional words |
| --- | --- | --- |
| 1 HELLO | Server | 23 = server PID after all eight workers register. Validate against the journal. |
| 2 HOLD | Controller | 3 = epoch starting at 1, increasing by exactly one. 4 = time before the initial scan, strictly after the previous resumption. 5 = word 4 + 25,000,000. |
| 3 ACK | Server | Echo 3–5. 6 = time issuance stopped under the queue mutex. 7 = time all returns were published and retired. 8 = lifetime tickets issued. 9 = mask of outstanding tickets at hold, possibly zero. 10–17 = eight even lane stamps, including zeros. Their sum equals twice word 8. |
| 4 RESUME | Controller | Echo 3–17. 18–21 = two scan start/end pairs, each strictly increasing, first start at or after ACK, gap at least 1,000,000. 22 = time controller sealed the proof, at or after the second end. |
| 5 RESUMED | Server | Echo 3–22. 23 = decision time. Check receipt before the original deadline. |
| 6 CANCEL | Controller | 3 = current epoch, zero before the first hold. 23 = original reason code in 1–255. Always terminal. |
| 7 FAILED | Server | Best effort. 3 = current epoch. 23 = first terminal reason. |

The broker stops new tickets under the same lock as the queue counter and the publication of a read start.
An issued worker may still enter the kernel after HOLD. ACK requires every ticket retired and every corresponding completion published.
The journal remains stable during the pause. A valid RESUME allows issuance once the broker sends RESUMED within budget.
A delayed client must reject late delivery even if workers have since advanced. No HOLD is required for an idle reader.
The pause controls new read tickets only. An upload or slot map already prepared from complete reads may
still be queued. The broker never holds the queue lock across a GPU submission.

Keep the original observations, including each blocked task, identity and timing.
The controller must independently verify every relevant completed read, actual return length, EOF evidence,
unchanged lane identities and stamps, and two full clean scans before RESUME.
The server verifies the echoed snapshot and time bounds. It cannot certify the controller's observations.
A pause alone cannot identify the cause of an earlier wait.
Reject missing, overwritten, unverified or late evidence. Keep the existing safety checks at every transition.

Error codes 1–7 indicate transport, protocol, deadline, publication, read, dispatch or worker progress failure.
Controller cancellation records 256 plus its original code. Preserve the controller's own first reason even if communication fails.
An interrupted read produces one recorded return and stops the trial. A short return is valid only at the verified file boundary.
On failure discard the context. Pending reads must return before their buffers are freed.
Registration and slot progress have separate five-second watchdogs. Neither extends a HOLD deadline or interrupts a kernel wait.

## Standalone CPU checks

Use a private temporary directory and a C++17 compiler. The checks use anonymous files and sockets.

```sh
work=$(mktemp -d)
for name in test-moe-pread test-moe-drain; do
    g++ -std=c++17 -O1 -Wall -Wextra -Werror -pthread -Isrc -Iggml/include "tests/$name.cpp" -o "$work/$name" &&
    "$work/$name" || exit 1
done
```

The drain test uses simulated read callbacks and scan timestamps. It checks publication, active cancellation,
ordering, malformed messages, deadlines and shutdown. It establishes no GPU result or throughput estimate.
