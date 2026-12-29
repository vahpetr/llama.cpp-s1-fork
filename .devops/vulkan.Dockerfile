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

### Server, Server only
FROM base AS server

ENV LLAMA_ARG_HOST=0.0.0.0

COPY --from=build /app/full/llama /app/full/llama-server /app

WORKDIR /app

HEALTHCHECK CMD [ "curl", "-f", "http://localhost:8080/health" ]

ENTRYPOINT [ "/app/llama-server" ]
