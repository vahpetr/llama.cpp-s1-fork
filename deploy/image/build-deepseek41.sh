#!/bin/bash
# Called only by the DeepSeek builder stage, with networking disabled.
set -euo pipefail
export LC_ALL=C
commit=e73911744248162d8e3eb85e1a0ec695f29cc34e
test "$(git -C /repo rev-parse FETCH_HEAD)" = "$commit"
test "$(git -C /repo rev-parse FETCH_HEAD^{tree})" = 259215dbb53b985c3df5bc55e36cbcc92c9defc6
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
test "$(wc -l < /sources.sha256)" = 2846
echo 'a94636695c9fb2fa1a95cd4bfcbc882135cfddbe3b0d72ea0fe68cfb2a391904  /sources.sha256' | sha256sum -c -

cd /build
cmake -G 'Unix Makefiles' -S /src -B /build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS_RELEASE='-O1 -DNDEBUG' -DCMAKE_C_FLAGS_RELEASE='-O1 -DNDEBUG' \
  -DGGML_NATIVE=OFF -DGGML_CPU=ON -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_BACKEND_DL=OFF -DGGML_CCACHE=OFF \
  -DGGML_VULKAN=ON -DGGML_VULKAN_DSV41_KV=ON -DGGML_VULKAN_DSV41_KV_TEST=OFF -DGGML_VULKAN_DSV41_KV_RADV=OFF \
  -DGGML_VULKAN_CHECK_RESULTS=OFF -DGGML_VULKAN_RUN_TESTS=OFF -DGGML_VULKAN_VALIDATE=OFF \
  -DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_SYCL=OFF -DGGML_OPENCL=OFF \
  -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=ON -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CONNECT=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_SUBPROCESS=OFF \
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_COMMIT="$commit" -DLLAMA_BUILD_NUMBER=0
for flag in GGML_CPU GGML_VULKAN GGML_VULKAN_DSV41_KV LLAMA_BUILD_COMMON LLAMA_BUILD_TESTS BUILD_SHARED_LIBS LLAMA_BUILD_SERVER LLAMA_BUILD_TOOLS; do
    grep -Fxq "$flag:BOOL=ON" CMakeCache.txt
done
for flag in GGML_CPU_ALL_VARIANTS LLAMA_BUILD_EXAMPLES GGML_CUDA GGML_HIP GGML_OPENCL GGML_SYCL GGML_BACKEND_DL GGML_NATIVE GGML_CCACHE LLAMA_BUILD_APP LLAMA_CONNECT LLAMA_BUILD_UI LLAMA_USE_PREBUILT_UI LLAMA_SUBPROCESS LLAMA_OPENSSL GGML_VULKAN_DSV41_KV_TEST GGML_VULKAN_DSV41_KV_RADV; do
    grep -Fxq "$flag:BOOL=OFF" CMakeCache.txt
done
grep -Fxq "LLAMA_BUILD_COMMIT:UNINITIALIZED=$commit" CMakeCache.txt

cmake --build . -j1 --target llama-ui-assets
echo 'a748533897b49524f505c01e5d1f5729122ae7164bfcfc2c18eed87848b233a2  ui/apps/chat/ui.h' | sha256sum -c -
echo '57e6311478769248a87cfa68b73a2e9ad04f07d4ff3f9cdfc99a5a4fa55d7d17  ui/apps/chat/ui.cpp' | sha256sum -c -
cmake --build . -j1 --target test-dsv41-cache

# Exercise real scheduler reservations and the software Vulkan path on the build host.
export OMP_NUM_THREADS=1 LP_NUM_THREADS=1 GGML_VK_DISABLE_COOPMAT=1 GGML_VK_VISIBLE_DEVICES=0
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json LD_LIBRARY_PATH=/build/bin
test -s "$VK_DRIVER_FILES"
bin/test-dsv41-cache --cpu 2>&1 | grep -Fx 'cache=scalar cases=16 rejected=0 cpu_fallback=0'
bin/test-dsv41-cache --lavapipe 2>&1 | grep -Fx 'cache=lavapipe cases=16 rejected=5 cpu_fallback=0'
bin/test-dsv41-cache --reserve 2>&1 | grep -Fx 'reserve=lavapipe graphs=16 old_33_rejected=2 invalid_inputs=80'
cmake --build . -j1 --target ggml llama-server test-moe-policy test-moe-shadow test-moe-banks test-moe-cost test-vk-fa-mask
for target in policy shadow banks cost; do
    "bin/test-moe-$target"
done
bin/test-vk-fa-mask CPU 2>&1 | grep -Fx 'PASS backend=CPU cases=4 checks=20'
GGML_VK_FA_FORCE_SCALAR=1 bin/test-vk-fa-mask Vulkan0 2>&1 | grep -Fx 'PASS backend=Vulkan0 cases=4 checks=20'
bin/llama-server --version 2>&1 | grep -F "build 0, commit $commit)"
bin/llama-server --list-devices 2>&1 | grep -F '  Vulkan0: llvmpipe '
mkdir -p /opt/deepseek41/bin
for name in libggml-base.so.1 libggml-cpu.so.1 libggml-vulkan.so.1 libggml.so.1 \
            libllama-common.so.1 libllama-server-impl.so libllama.so.1 libmtmd.so.1 llama-server; do
    install -m 0555 "bin/$name" /opt/deepseek41/bin/
done
install -m 0555 /recipe/deepseek41-server /opt/deepseek41/llama-server
install -m 0555 "$shaderlib" /opt/deepseek41/bin/
doc=/opt/deepseek41/share/doc
install -Dm0444 /usr/share/common-licenses/Apache-2.0 "$doc/Apache-2.0"
for pkg in libshaderc1 spirv-headers; do
    install -Dm0444 "/usr/share/doc/$pkg/copyright" "$doc/$pkg/copyright"
done
cd /src
for file in LICENSE licenses/* vendor/cpp-httplib/LICENSE vendor/hash/rotate-bits/LICENSE.md \
            vendor/hash/{sha256,xxhash}/LICENSE vendor/wuffs/LICENSE; do
    install -Dm0444 "$file" "$doc/llama.cpp/$file"
done
