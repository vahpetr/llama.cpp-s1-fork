# llama.cpp for Strix Halo

The Linux amd64 tags `v88` and `v88k` share one image. The default
Vulkan GGUF server includes a Web UI with a context check before sending.
Bring your own model weights.

For direct RAD1 inference on Radeon 8060S (gfx1151), use
`/opt/rad1/serve` with `qwen4`, `flashnext`, `mistral5`, `muse`,
`deepseek41` or `hy41`. All six support image input with the matching
checkpoints. Qwen4, Flash-Next, Muse and Hy4.1 also support video.
Check Qwen4 settings without GPU access or model files.

```bash
docker run --rm --network none --read-only --cap-drop ALL --user 65532:65532 \
  --entrypoint /opt/rad1/serve vahpetr/llama-cpp-s1-fork:v88 qwen4 --check
```

See the [setup guide](https://github.com/vahpetr/llama.cpp-s1-fork/blob/s1-public/deploy/rad1/README.md)
for memory requirements, model checksums and loopback-only examples.
The configured token limit does not guarantee capacity under load.
