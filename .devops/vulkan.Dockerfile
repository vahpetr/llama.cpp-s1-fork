ARG UBUNTU_VERSION=26.04
ARG BUILD_DATE=N/A
ARG APP_VERSION=N/A
ARG APP_REVISION=N/A

ARG NODE_VERSION=24

FROM docker.io/node:$NODE_VERSION AS web-src

ARG APP_VERSION

WORKDIR /app/tools/ui

COPY tools/ui/package.json tools/ui/package-lock.json ./
RUN npm ci

COPY tools/ui/ ./

FROM web-src AS web
RUN LLAMA_BUILD_NUMBER="$APP_VERSION" npm run build

FROM web-src AS s1-web
RUN test ! -e dist && LLAMA_BUILD_NUMBER=s1-source npm run build && \
    test -s dist/index.html && test -s dist/build.json && test -s dist/_app/version.json

FROM docker.io/ubuntu:$UBUNTU_VERSION AS build-src

# Install build tools
RUN apt update && apt install -y git build-essential cmake wget xz-utils

# Install SSL and Vulkan SDK dependencies
RUN apt install -y libssl-dev curl \
    libxcb-xinput0 libxcb-xinerama0 libxcb-cursor-dev libvulkan-dev glslc spirv-headers

# Build it
WORKDIR /app

COPY . .

FROM build-src AS build
COPY --from=web /app/tools/ui/dist tools/ui/dist

RUN cmake -B build -DGGML_NATIVE=OFF -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON && \
    cmake --build build --config Release -j$(nproc)

RUN mkdir -p /app/lib && \
    find build -name "*.so*" -exec cp -P {} /app/lib \;

RUN mkdir -p /app/full \
    && cp build/bin/* /app/full \
    && cp *.py /app/full \
    && cp -r conversion /app/full \
    && cp -r gguf-py /app/full \
    && cp -r requirements /app/full \
    && cp requirements.txt /app/full \
    && cp .devops/tools.sh /app/full/tools.sh

## Standalone build for the public S1 profiles. Use a clean source archive.
FROM build-src AS s1-build
ARG S1_BUILD_JOBS=2
COPY --from=s1-web /app/tools/ui/dist tools/ui/dist
RUN test "$S1_BUILD_JOBS" -gt 0 && test -s tools/ui/dist/index.html && \
    cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_VULKAN=ON \
        -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_UI_GZIP=ON \
        -DLLAMA_SUBPROCESS=ON -DMTMD_VIDEO=ON && \
    cmake --build build --target ggml-vulkan -j1 && \
    cmake --build build -j "$S1_BUILD_JOBS" && \
    mkdir -p /app/lib && find build -name "*.so*" -exec cp -P {} /app/lib \;

## Base image
FROM docker.io/ubuntu:$UBUNTU_VERSION AS runtime

ARG BUILD_DATE=N/A
ARG APP_VERSION=N/A
ARG APP_REVISION=N/A
ARG IMAGE_URL=https://github.com/ggml-org/llama.cpp
ARG IMAGE_SOURCE=https://github.com/ggml-org/llama.cpp
LABEL org.opencontainers.image.created=$BUILD_DATE \
      org.opencontainers.image.version=$APP_VERSION \
      org.opencontainers.image.revision=$APP_REVISION \
      org.opencontainers.image.title="llama.cpp" \
      org.opencontainers.image.description="LLM inference in C/C++" \
      org.opencontainers.image.url=$IMAGE_URL \
      org.opencontainers.image.source=$IMAGE_SOURCE

RUN apt-get update \
    && apt-get install -y libgomp1 curl ffmpeg libvulkan1 mesa-vulkan-drivers \
    libglvnd0 libgl1 libglx0 libegl1 libgles2 \
    && apt autoremove -y \
    && apt clean -y \
    && rm -rf /tmp/* /var/tmp/* \
    && find /var/cache/apt/archives /var/lib/apt/lists -not -name lock -type f -delete \
    && find /var/cache -type f -delete

FROM runtime AS base
COPY --from=build /app/lib/ /app

### Full
FROM base AS full

COPY --from=build /app/full /app

WORKDIR /app

ENV PATH="/root/.venv/bin:/root/.local/bin:${PATH}"

# Flag for compatibility with pip
ARG UV_INDEX_STRATEGY="unsafe-best-match"
RUN apt-get update \
    && apt-get install -y \
    build-essential \
    curl \
    git \
    ca-certificates \
    && curl -LsSf https://astral.sh/uv/install.sh | sh \
    && uv python install 3.13 \
    && uv venv --python 3.13 /root/.venv \
    && uv pip install --python /root/.venv/bin/python -r requirements.txt \
    && apt autoremove -y \
    && apt clean -y \
    && rm -rf /tmp/* /var/tmp/* \
    && find /var/cache/apt/archives /var/lib/apt/lists -not -name lock -type f -delete \
    && find /var/cache -type f -delete

ENTRYPOINT ["/app/tools.sh"]

### Light, CLI only
FROM base AS light

COPY --from=build /app/full/llama /app/full/llama-cli /app/full/llama-completion /app

WORKDIR /app

ENTRYPOINT [ "/app/llama-cli" ]

### S1 profiles, opt in with --target s1-server
FROM runtime AS s1-server

RUN apt-get update && apt-get install -y --no-install-recommends \
        git openssh-client ripgrep ca-certificates && \
    rm -rf /var/lib/apt/lists/* && dd if=/dev/null iflag=nocache count=0 status=none

ENV LLAMA_ARG_HOST=0.0.0.0
COPY --from=s1-build /app/lib/ /app/
COPY --from=s1-build /app/build/bin/llama /app/build/bin/llama-server /app/build/bin/llama-tokenize /app/
WORKDIR /app
HEALTHCHECK CMD [ "curl", "-f", "http://localhost:8080/health" ]
ENTRYPOINT [ "/app/llama-server" ]

### [TAG_V82_IMAGE] Refresh the main engine on the v81 amd64 image only with --target s1-v82.
FROM build-src AS s1-v82-build
ARG S1_BUILD_JOBS=2
COPY --from=s1-web /app/tools/ui/dist tools/ui/dist
RUN --network=none set -eu; \
    test "$(dpkg --print-architecture)" = amd64; \
    test "$S1_BUILD_JOBS" -gt 0; \
    test -s tools/ui/dist/index.html; \
    cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
        -DGGML_VULKAN=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=OFF \
        -DCMAKE_PROJECT_INCLUDE=/app/deploy/image/s1-v82.cmake \
        -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_UI_GZIP=ON \
        -DLLAMA_BUILD_TESTS=ON -DLLAMA_SUBPROCESS=ON -DMTMD_VIDEO=ON \
        -DLLAMA_BUILD_NUMBER=11402 -DLLAMA_BUILD_COMMIT=ffb9df672-s1-v82-source; \
    cmake --build build --target ggml-vulkan -j1; \
    cmake --build build -j "$S1_BUILD_JOBS" --target llama-server llama-tokenize \
        test-memory-admission test-device-lost test-cache-compat-key; \
    ctest --test-dir build --output-on-failure --no-tests=error \
        -R '^test-(memory-admission|device-lost|cache-compat-key)$'; \
    mkdir /out; \
    cd build/bin; \
    cp libllama.so.0.3.0 libllama-common.so.0.3.0 libmtmd.so.0.3.0 \
        libllama-server-impl.so llama-server llama-tokenize libggml-vulkan.so /out/

FROM docker.io/vahpetr/llama-cpp-s1-fork@sha256:0a258f64918abab074c6055f6c3310c5a9340ce5af3f8aa1ce2e0e148e17ad08 AS s1-v82
COPY --from=s1-v82-build /out/ /app/
RUN --network=none set -eu; \
    cd /app; \
    deps="$(ldd -r ./llama-server ./llama-tokenize ./*.so* 2>&1)"; \
    if printf '%s\n' "$deps" | grep -Eq 'not found|undefined symbol|relocation error'; then \
        printf '%s\n' "$deps" >&2; exit 1; \
    fi; \
    version="$(./llama-server --version 2>&1)"; \
    printf '%s\n' "$version" | grep -F 'build 11402, commit ffb9df672-s1-v82-source)'; \
    deepseek="$(/opt/deepseek41/llama-server --version 2>&1)"; \
    printf '%s\n' "$deepseek" | grep -F 'build 0, commit 41a7f3c68c01af07d5be88a5887908484c647523)'
LABEL org.opencontainers.image.version=ffb9df672-s1-v82-source

FROM docker.io/ubuntu:26.04 AS s1-hy41-builder
RUN test "$(dpkg --print-architecture)" = amd64 \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates git build-essential cmake glslc libvulkan-dev spirv-headers \
        libshaderc-dev=2026.1-1 libshaderc1=2026.1-1 mesa-vulkan-drivers \
    && mkdir -p /shaderc/usr/include \
    && cp -a /usr/include/shaderc /shaderc/usr/include/
RUN git init -q /repo \
    && git -C /repo fetch --no-tags --depth=1 https://github.com/vahpetr/llama.cpp-s1-fork.git \
        dca54bdf2cb897160df61357ebc66e8c5559d03b
COPY deploy/image/build-hy41.sh deploy/image/system-shaderc.cmake deploy/image/hy41-server /recipe/
RUN --network=none bash /recipe/build-hy41.sh

# [TAG_HY41_DFLY] Keep both server ABIs outside /app.
FROM s1-v82 AS s1-v83
COPY --from=s1-hy41-builder --chown=0:0 --chmod=0555 /opt/hy41/ /opt/hy41/
COPY --from=s1-web --chown=0:0 --chmod=0555 /app/tools/ui/dist/ /opt/hy41/ui/
RUN --network=none set -eu; \
    test -s /opt/hy41/ui/index.html; \
    version="$(/opt/hy41/llama-server --version 2>&1)"; \
    printf '%s\n' "$version" | grep -F 'commit e73911744-dfly-9c3441fb2)'
LABEL org.opencontainers.image.version=ffb9df672-s1-v83-source

# [TAG_V84_RAD] The extended deadlines require a separate build and pinned YAML.
FROM build-src AS s1-long-source
RUN --network=none git apply --no-index --unidiff-zero deploy/image/gateway-long.patch

FROM golang@sha256:116c17d8c68fa18fe4d06e6701246279c4640780f2b45d91282fa33b3bc8e3b1 AS s1-go
WORKDIR /src
ENV CGO_ENABLED=0 GOTOOLCHAIN=local GOPROXY=off GOMAXPROCS=3 GOMEMLIMIT=500MiB

FROM s1-go AS s1-gw
COPY tools/radiance-gateway/ ./
RUN --network=none go test -timeout 15s -count=1 -v ./... && \
    go build -trimpath -buildvcs=false -ldflags="-s -w -buildid=" -o /serve . && \
    echo 'd5015a3285f5e30cd1a2448069e8c2485c00cb98ef7d62dc8f09a3591cacd000  /serve' | sha256sum -c -

FROM s1-go AS s1-gw-long
COPY --from=s1-long-source /app/tools/radiance-gateway/ ./
RUN --network=none go test -timeout 15s -count=1 -v ./... && \
    go build -trimpath -buildvcs=false -ldflags="-s -w -buildid=" -o /serve . && \
    echo '15001c930b7a81cfba3665e48f8c16955f9faf1cbb8e26408edb3f91d262c10f  /serve' | sha256sum -c -

FROM stilldeadcode/radiance@sha256:4ffffc0fc6415aedb17a276ee1eb28c2e49bb73b7756714040c02ae59ef571b2 AS s1-rad-engine
FROM s1-v83 AS s1-v84
COPY --from=s1-rad-engine /opt/radiance/ /opt/radiance/
COPY --from=s1-rad-engine /usr/lib/x86_64-linux-gnu/ /opt/radiance/runtime/lib/
COPY --from=s1-rad-engine /lib64/ld-linux-x86-64.so.2 /opt/radiance/runtime/
COPY --from=s1-rad-engine /usr/share/common-licenses/ /opt/radiance/runtime/common-licenses/
COPY --from=s1-rad-engine /usr/share/doc/ /opt/radiance/runtime/doc/
COPY --from=s1-go /usr/local/go/LICENSE /opt/radiance/share/doc/gateway/GO.LICENSE
COPY LICENSE /opt/radiance/share/doc/gateway/LLAMA.LICENSE
COPY --from=s1-gw --chmod=0555 /serve /opt/radiance/serve
LABEL org.opencontainers.image.version=ffb9df672-s1-v84-source

FROM s1-v84 AS s1-v84-long
COPY --from=s1-gw-long --chmod=0555 /serve /opt/radiance/serve
LABEL org.opencontainers.image.version=ffb9df672-s1-v84-long-source

# [TAG_S1_RAD_1M_R1] Preserve the v84-long target and add one more exact 1M YAML.
FROM s1-long-source AS s1-long-r1-source
RUN --network=none git apply --no-index --unidiff-zero deploy/image/gateway-long-r1.patch

FROM s1-go AS s1-gw-long-r1
COPY --from=s1-long-r1-source /app/tools/radiance-gateway/ ./
RUN --network=none go test -timeout 15s -count=1 -v ./... && \
    go build -trimpath -buildvcs=false -ldflags="-s -w -buildid=" -o /serve . && \
    echo '64d644c5d5c41e9fbb14e56c617b5983de27c66ba9b8c0c1dbf5346ae2f03e33  /serve' | sha256sum -c -

FROM s1-v84-long AS s1-v84-long-r1
COPY --from=s1-gw-long-r1 --chmod=0555 /serve /opt/radiance/serve
LABEL org.opencontainers.image.version=ffb9df672-s1-v84-long-r1-source

# [TAG_S1_RAD_V85] BUILD=1 for the gateway alone. Use deploy/image for the HIP toolchain.
# Preserve the complete GGML library set from the published long-context image.
FROM docker.io/vahpetr/llama-cpp-s1-fork@sha256:9be1a1ef6cb84c95bed3d5dbdd880860aafcbb37fd8689a17f0daf2cb29d7aca AS s1-v85-gateway
COPY --from=s1-gw-long-r1 --chmod=0555 /serve /opt/radiance/serve
LABEL org.opencontainers.image.version=ffb9df672-s1-v85-gateway-source

### Server, Server only
FROM base AS server

ENV LLAMA_ARG_HOST=0.0.0.0

COPY --from=build /app/full/llama /app/full/llama-server /app

WORKDIR /app

HEALTHCHECK CMD [ "curl", "-f", "http://localhost:8080/health" ]

ENTRYPOINT [ "/app/llama-server" ]
