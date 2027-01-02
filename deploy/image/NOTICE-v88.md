# Additional changes in S1 v88

The media server and direct CLI use Radiance 2.14.0, revision
9de96b5faed138c869a36611e8f269d229454c4c, Copyright 2026 Deadcode and the
radiance contributors. See /opt/rad1/licenses for the accompanying Apache
2.0 license, NOTICE, IMPORT.md and third-party notices. This version
rebuilds all five model plugins and both executables with the S1 host patches,
token ID support, image decoding and optional dynamic KV allocation.
The build script and patch are in tools/rad1-direct in the source release.

This build dynamically links FFmpeg 8.1.3 from the parent image. The
corresponding upstream source is https://ffmpeg.org/releases/ffmpeg-8.1.3.tar.xz.
The same shared libraries and notices remain in the image. No model files
are included. The separately built llama.cpp UI includes a pre-send budget
check for new messages and for requests following context compaction.
