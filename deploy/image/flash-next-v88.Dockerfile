# [TAG_RAD1_KV_PREALLOC] Retain the v86 text runtime and GGUF entrypoint.
FROM docker.io/vahpetr/llama-cpp-s1-fork@sha256:bdd1492aa7fe1747fec592a3719ce64e9e979ea92d46af25f27c3ec1a5d36c60
COPY --chown=0:0 opt/ /opt/
ENV LLAMA_ARG_STATIC_PATH=/opt/s1-ui-v88
LABEL org.opencontainers.image.version="ffb9df672-s1-v88" \
      org.opencontainers.image.created="2027-01-02T08:30:00Z" \
      org.opencontainers.image.description="Vulkan GGUF and media-aware RAD1 inference on gfx1151" \
      s1.rad1.fork.base="b3b145ef45d53aa888a22b7528765fd2448ff62c" \
      s1.rad1.ffmpeg="8.1.3" \
      s1.rad1.kv-prealloc="opt-in" \
      s1.ui.path="/opt/s1-ui-v88"
