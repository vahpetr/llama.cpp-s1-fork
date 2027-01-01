#!/usr/bin/env bash
# Пересборка из проверенного дерева выпуска. Ни GPU, ни работающий сервер не нужны.
set -euo pipefail
umask 022
src=$(cd "$(dirname "$0")" && pwd)
base=$(realpath -e "$1")
archive=$(realpath -e "$2")
out=$(realpath -m "$3")
mkdir "$out"
cd "$out"
parent=flash-next:vulkan-v85
test "$(docker image inspect -f '{{.Id}}' "$parent")" = sha256:a23df76dece308f59c48398a306a3c6c3ea7b11d20cc8c16b9f42ae90d7481fd
echo "7138d28c96d9d3e3af4ee3d8cad72741f8ffb40da90c1112235dea3ecd3178a3  $archive" | sha256sum -c -
(cd "$base"; sha256sum -c "$src/inputs.sha256")
mkdir lib
docker run --rm --network none --entrypoint tar "$parent" -C /opt/radiance/runtime/lib -cf - \
  libavcodec.so.62 libavformat.so.62 libavutil.so.60 libswresample.so.6 libswscale.so.9 | tar xf - -C lib
tar xf "$archive"
(cd ffmpeg-8.1.3; ./configure --disable-all --disable-x86asm --disable-autodetect > ../ff.log)
cp "$src/test.cpp" .
python3 -IB "$src/build.py" "$base" "$out"
mkdir -p context/rad1/{standard/bin,profiles}
install -m 755 radiance llama-rad1-direct context/rad1/standard/bin/
cp "$src/Dockerfile" context/
docker run --rm --network none --entrypoint cat "$parent" /opt/rad1/profiles/qwen4.yaml |
  sed 's/mm-max-patches: 0/mm-max-patches: 16384/;s/gpu-memory-mib: 77824/gpu-memory-mib: 61440/' > context/rad1/profiles/qwen4.yaml
docker run --rm --network none --entrypoint cat "$parent" /opt/rad1/runtime.sha256 > old.sha
(cd context/rad1; { grep -vE '  (standard/bin/(llama-rad1-direct|radiance)|profiles/qwen4.yaml)$' ../../old.sha
  sha256sum standard/bin/* profiles/qwen4.yaml; } | LC_ALL=C sort -k2 >runtime.sha256)
docker build --network none --iidfile "$out/image.id" context
img=$(cat image.id)
docker run --rm --read-only --network none --entrypoint sh "$img" -c 'cd /opt/rad1 && sha256sum -c --quiet runtime.sha256'
python3 - <<'PY'
from PIL import Image
for typ in ('png','webp','jpeg'):
    Image.new('RGB',(32,32),'red').save('red.'+typ)
PY
for ext in png jpeg webp; do
  docker run --rm -i --read-only --network none --cap-drop ALL --user 65532:65532 \
    -v "$out/test:/test:ro" --entrypoint /opt/radiance/runtime/ld-linux-x86-64.so.2 "$img" \
    --inhibit-cache --library-path /opt/radiance/runtime/lib:/opt/radiance/lib /test < "red.$ext"
done
