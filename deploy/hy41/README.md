# Hy4.1 Flash GGUF with DFly on Vulkan

The `v84` image includes the v83 Hy server and WebUI. It installs its own
Vulkan libraries under `/opt/hy41` and uses the [s1-hy41 source](https://github.com/vahpetr/llama.cpp-s1-fork/tree/dca54bdf2cb897160df61357ebc66e8c5559d03b).
That branch applies the combined changes from [llama.cpp PR 35929](https://github.com/ggml-org/llama.cpp/pull/35929)
by am17an and ServeurpersoCom to the separate DeepSeek branch. The two
profiles below are text-only, use F16 KV and greedy DFly2.1 with up to
three draft tokens, and have one volatile slot.

| Profile | Main quant | Context | Batch / microbatch | Verification |
|---|---|---:|---|---|
| [Default](docker-compose.hy4.1-flash.yml) | IQ4_XS | 32,768 | 1,024 / 1,024 | 2,048 and 8,192 input tokens, 64 generated tokens |
| [Capacity test](docker-compose.hy4.1-flash-long.yml) | Q3_K_M | 1,048,576 | 512 / 64 | Full allocation, retrieval through position 8,192 |

On a Ryzen AI Max+ 395 with 128 GB RAM, 108 GiB GTT and RADV, the default
after warmup measured 392 prompt and 33.7 generated tokens/s at 2,048
input tokens, and 341 and 24.8 at 8,192. Changing to a 2,048-token
microbatch changed some greedy token IDs. These are synthetic inputs.
Neither full-depth quality nor full-depth throughput at 1M was tested.

## Prepare weights

Use the [Xylolabs revision](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF/tree/b67de57dd9c651dd0a018dbdb3b49afd5bd124c7)
for both shards and the [ISTA revision](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF/tree/1e76e3634beefba9d6462a81778ed27a23802da7)
for the Q8_0 draft only. Check the upstream model terms. Both quants
share identical IQ4_NL Engram bytes in the second shard and can use hard
links when kept together. No extra projector or separate PLE file is needed.

From the repository root with the Hugging Face CLI installed, set `quant`
to `IQ4_XS` or `Q3_K_M`.

```bash
set -euo pipefail
export HY41_MODELS_DIR=/srv/models/hy41
quant=IQ4_XS
hf download Xylolabs/Hy4.1-flash-GGUF \
  "Hy4.1-flash-$quant-00001-of-00002.gguf" "Hy4.1-flash-$quant-00002-of-00002.gguf" \
  --revision b67de57dd9c651dd0a018dbdb3b49afd5bd124c7 --local-dir "$HY41_MODELS_DIR"
hf download ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF dfly-Hy4.1-flash-Q8_0.gguf \
  --revision 1e76e3634beefba9d6462a81778ed27a23802da7 --local-dir "$HY41_MODELS_DIR"
manifest="$PWD/deploy/hy41/MODELS.sha256"
(cd "$HY41_MODELS_DIR" && grep -E "dfly-|-$quant-" "$manifest" | sha256sum --strict -c -)
```

## Start one profile

Use local SSD storage, an idle GPU and a non-root account. Check
`/dev/dri/renderD128` and the available memory before loading. Our test
required at least 92,649 MiB available for the default and 109,122 MiB
for the capacity test, plus 9 GiB free swap in each case. The latter
assumed initial GTT use at most 256 MiB and a 4 GiB graph reserve. These
are admission estimates. Compose does not enforce them or watch memory
pressure. Monitor available memory and stop if it falls below 8 GiB.

```bash
export HY41_UID="$(id -u)" HY41_GID="$(id -g)"
export RENDER_GID="$(stat -c %g /dev/dri/renderD128)"
file=deploy/hy41/docker-compose.hy4.1-flash.yml
if [ "$quant" = Q3_K_M ]; then file=deploy/hy41/docker-compose.hy4.1-flash-long.yml; fi
docker compose -f "$file" config --quiet
docker compose -f "$file" pull
docker compose -f "$file" up -d --wait --wait-timeout 420
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
```

Use `http://127.0.0.1:8000/` locally. The listener has no authentication.
After clients finish, run `docker compose -f "$file" down`.
