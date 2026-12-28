# syntax=docker/dockerfile:1
# docker build --platform linux/amd64 -t llama-s1:v81-local deploy/image
FROM docker.io/ubuntu:26.04 AS builder
RUN test "$(dpkg --print-architecture)" = amd64 \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates git build-essential cmake glslc libvulkan-dev spirv-headers \
        libshaderc-dev=2026.1-1 libshaderc1=2026.1-1 mesa-vulkan-drivers \
    && mkdir -p /shaderc/usr/include \
    && cp -a /usr/include/shaderc /shaderc/usr/include/
RUN git init -q /repo \
    && git -C /repo fetch --no-tags --depth=1 https://github.com/vahpetr/llama.cpp-s1-fork.git \
        e73911744248162d8e3eb85e1a0ec695f29cc34e
COPY build-deepseek41.sh system-shaderc.cmake deepseek41-server /recipe/
RUN --network=none bash /recipe/build-deepseek41.sh

# Retain the amd64 v80 root filesystem, entry point and default environment.
FROM docker.io/vahpetr/llama-cpp-s1-fork@sha256:b8731bf0157d091360be960160c9cf0cb6755575ff76beb43cd06b90aa0f5753
COPY --from=builder --chown=0:0 --chmod=0555 /opt/deepseek41/ /opt/deepseek41/
RUN --network=none set -eu; \
    unset LD_PRELOAD LD_AUDIT GGML_BACKEND_PATH CDPATH; \
    export LD_LIBRARY_PATH=/opt/deepseek41/bin; \
    cd /opt/deepseek41/bin; \
    deps="$(ldd -r ./llama-server ./*.so* 2>&1)"; \
    if printf '%s\n' "$deps" | grep -Eq 'not found|undefined symbol|/app/'; then \
        printf '%s\n' "$deps" >&2; exit 1; \
    fi; \
    /opt/deepseek41/llama-server --version; \
    unset VK_ICD_FILENAMES VK_ADD_DRIVER_FILES; \
    export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json; \
    devices="$(GGML_VK_VISIBLE_DEVICES=0 /opt/deepseek41/llama-server --list-devices 2>&1)"; \
    printf '%s\n' "$devices" | grep -F '  Vulkan0: llvmpipe '
LABEL org.opencontainers.image.version=ffb9df672-s1-v81-source \
      s1.deepseek41.tree=259215dbb53b985c3df5bc55e36cbcc92c9defc6
