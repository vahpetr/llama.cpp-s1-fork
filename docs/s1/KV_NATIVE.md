# DSV4.1 compressed KV in a Vulkan graph

This experiment uses the model's real compressed-row writes, index projection
and sparse attention. It requires the linked Vulkan backend and a server built
with `-DGGML_VULKAN=ON -DGGML_VULKAN_DSV41_KV=ON`. Leave
`GGML_VULKAN_DSV41_KV_TEST` and `GGML_VULKAN_DSV41_KV_RADV` off. Those select
the older synthetic graph probe.

Keep `LLAMA_DSV41_KV_CPU` unset. Select the comparison in the environment
of a fresh process for each run.

| LLAMA_DSV41_KV_VULKAN | Compressed-row storage | Index queries |
| --- | --- | --- |
| unset | original F16, 1,280 bytes | original |
| qdq | 640 F32 values after rounding, 2,560 bytes | rounded |
| packed | 89 words, 356 bytes | rounded |

The K payload is eight 36-byte NVFP4 blocks for 512 coordinates. The index
payload is four 17-byte MXFP4 blocks for 128 coordinates. Quantization uses
the BF16 rounding and code tables in [the CPU reference](KV_CPU.md). The
`qdq` control stores the reconstructed values. In packed mode the Lightning
indexer reads index bytes directly, and the gather shader restores K only
for the selected rows. Both modes use the same Lightning reduction, masks,
candidate selection, top-k and ordered gather. Masked selections produce
zeros and keep their negative-infinity attention masks. Writes address the
full physical cache including the reserved dummy destination. Reads use
the current padded view and the model's causal mask.

Use a single Vulkan device, one slot, all attention layers on that device,
explicit Flash Attention, 8,192 context tokens, batch and microbatch 32,
`LLAMA_DSV41_SPARSE=1`, F16 key and value types, causal attention and
no speculative decoding, state files, checkpoints or disk KV. Unsupported
configuration or an unavailable backend callback prevents use of the mode.
Raw sliding-window KV and recurrent compressor state keep their original
formats. A graph may contain CPU operations elsewhere. These four cache
operations must run on Vulkan. The decoder compares the four device counts
and the sticky error word with the submitted custom nodes at each graph
boundary, and rejects CPU execution of those nodes.

For three CSA producers at ratio 2 and one HCA producer at ratio 1,
8,192 tokens give 20,480 compressed rows. The compressed payload alone
takes 25 MiB, 50 MiB or 6.953125 MiB respectively. Measure the allocated
buffers as well, including backend alignment, scratch and the shared
five-word device status. A smaller compressed payload does not predict
an equal change in total memory use or wall time.

## Verification

Build `test-dsv41-cache` explicitly. Run `--cpu` for the scalar fixture.
Run `--lavapipe` with only the software ICD exposed to check custom-node
execution and negative cases without model weights. These checks do not
establish accuracy or performance on a physical GPU.

Use identical prompt IDs, sampling and log-probability settings for
all three runs. Start with 128 and 1,024 tokens and include generation
across a CSA block boundary. Check the mode and row width on startup,
the four operation counts and both error fields on shutdown, allocated
buffer sizes and the actual prompt and decode counts. Compare the first
token distribution against F16 on the same prefix. Compare all returned
IDs and probabilities for qdq and packed on matched prefixes. Once
generated tokens differ, later distributions have different inputs.
Keep timing comparisons separate from quality claims.
