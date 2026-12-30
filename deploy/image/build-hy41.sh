#!/bin/bash
# Called only by the [TAG_HY41_DFLY] Hy4.1 builder stage, with networking disabled.
set -euo pipefail
export LC_ALL=C
commit=dca54bdf2cb897160df61357ebc66e8c5559d03b
test "$(git -C /repo rev-parse FETCH_HEAD)" = "$commit"
test "$(git -C /repo rev-parse FETCH_HEAD^{tree})" = 4bb09f1c1e55eb639a52e42bf31bf57c799526cf
shaderlib=/usr/lib/x86_64-linux-gnu/libshaderc.so.1
echo "65e92b482fb5cda8b834e8d7dc4186a6ffed0e3b1c7376b8fbf52ebb546119ca  $shaderlib" | sha256sum -c -
mkdir /src /build
git -C /repo archive --format=tar FETCH_HEAD \
    CMakeLists.txt LICENSE cmake include ggml src vendor licenses common tools tests \
    ui/apps/chat/CMakeLists.txt ui/apps/chat/ui.h.in ui/apps/chat/ui.cpp.in scripts/ui-assets.cmake |
  tar -xf - -C /src --exclude=tools/mtmd/test-1.jpeg --exclude=tools/mtmd/test-2.mp3 \
    --exclude=tools/mtmd/test-3.mp4 --exclude=tools/mtmd/tests/test-1-positive.png
shaderc=/src/ggml/src/ggml-vulkan/cmake/shaderc.cmake
echo "a43b29a97cf048a011b1c28cd92e6cd266465dfd78dc21c7fc95ad31f8453f5b  $shaderc" | sha256sum -c -
install -m 0644 /recipe/system-shaderc.cmake "$shaderc"
find /src -type f -print0 | sort -z | xargs -0 sha256sum > /sources.sha256
test "$(wc -l < /sources.sha256)" = 2847
echo '28b143d169b045be454214c6d174ff04ad5f9d8b916a29992d91ce6b7b67d848  /sources.sha256' | sha256sum -c -

cd /build
cmake -G 'Unix Makefiles' -S /src -B /build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_DISABLE_FIND_PACKAGE_Git=ON -DGIT_EXECUTABLE=OFF -DGIT_EXE=OFF \
  -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG' -DCMAKE_C_FLAGS_RELEASE='-O1 -DNDEBUG' \
  -DGGML_NATIVE=OFF -DGGML_CPU=ON -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BACKEND_DL=OFF -DGGML_CCACHE=OFF \
  -DGGML_VULKAN=ON -DGGML_VULKAN_DSV41_KV=ON -DGGML_VULKAN_DSV41_KV_TEST=OFF -DGGML_VULKAN_DSV41_KV_RADV=OFF \
  -DGGML_VULKAN_CHECK_RESULTS=OFF -DGGML_VULKAN_RUN_TESTS=OFF -DGGML_VULKAN_VALIDATE=OFF \
  -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_SYCL=OFF -DGGML_OPENCL=OFF \
  -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=ON -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CONNECT=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_SUBPROCESS=OFF \
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_COMMIT=e73911744-dfly-9c3441fb2 -DLLAMA_BUILD_NUMBER=0
cmake --build /build -j1 --target llama-server test-llama-archs
cp /usr/lib/x86_64-linux-gnu/libshaderc.so.1 /build/bin/
export LD_LIBRARY_PATH=/build/bin VK_DRIVER_FILES=/dev/null
/build/bin/test-llama-archs -a '^(hy_v4_flash|moshi|hy_v4_next_dfly)$' -b CPU -s 42
bin/llama-server --version 2>&1 | grep -F "build 0, commit e73911744-dfly-9c3441fb2)"
mkdir -p /opt/hy41/bin
for name in libggml-base.so.1 libggml-cpu.so.1 libggml-vulkan.so.1 libggml.so.1 \
            libllama-common.so.1 libllama-server-impl.so libllama.so.1 libmtmd.so.1 llama-server; do
    install -m 0555 "bin/$name" /opt/hy41/bin/
done
install -m 0555 /recipe/hy41-server /opt/hy41/llama-server
install -m 0555 "$shaderlib" /opt/hy41/bin/
doc=/opt/hy41/share/doc
install -Dm0444 /usr/share/common-licenses/Apache-2.0 "$doc/Apache-2.0"
for pkg in libshaderc1 spirv-headers; do
    install -Dm0444 "/usr/share/doc/$pkg/copyright" "$doc/$pkg/copyright"
done
cd /src
for file in LICENSE licenses/* vendor/cpp-httplib/LICENSE vendor/hash/rotate-bits/LICENSE.md \
            vendor/hash/{sha256,xxhash}/LICENSE vendor/wuffs/LICENSE; do
    install -Dm0444 "$file" "$doc/llama.cpp/$file"
done
