# Qwen4 Vision for a local v85 build

For the **v88** image use the [full rebuild](../../../deploy/image/README.md#build-and-verify-v88).
The older recipe below preserves the v85 HIP kernels, model architectures,
chat handler and optimizations. Only two Radiance 2.14.0 translation units,
`core/mm/media.cpp` and `core/mm/mp4.cpp`, depend on `RAD_HAVE_FFMPEG`.
The script rebuilds them from verified sources, replaces the objects in
a copy of the archive and relinks both standard programs. The parent
image already supplies FFmpeg. The experimental aligned build stays intact.

Use the original v85 build tree after the base and relink stages, with
its SDKs and Ninja installed. You also need the local image
`flash-next:vulkan-v85`, the [FFmpeg 8.1.3 archive](https://ffmpeg.org/releases/ffmpeg-8.1.3.tar.xz),
Python with Pillow and a new output directory. The script runs commands
from the build tree. Use a trusted tree and run as its owner.

```bash
bash tools/rad1-direct/vision/rebuild.sh "$V85_BUILD" "$FFMPEG_ARCHIVE" "$OUTPUT"
```

The script verifies the inputs and image checksums, tests PNG, JPEG and
WebP decoding on the CPU and records the image ID in `image.id`. It
leaves the active tag untouched. Docker metadata can change the ID
across builds. Compare the binaries before updating any pinned version
in piagent.

The v85 deployment needs a separate piagent Compose profile with
`mm-max-patches: 16384`. Older text profiles mount their own YAML over the
bundled file. To test image recognition use the actual v85 Vision server
`/opt/rad1/serve qwen4`. The `--check` option validates configuration only.
