# [TAG_S1_RAD_V85] Published amd64 gateway and Vulkan payload pinned below.
FROM docker.io/vahpetr/llama-cpp-s1-fork@sha256:9be1a1ef6cb84c95bed3d5dbdd880860aafcbb37fd8689a17f0daf2cb29d7aca
COPY --chown=0:0 rad1/ /opt/rad1/
LABEL org.opencontainers.image.version="ffb9df672-s1-v85" \
      s1.rad1.platform="gfx1151" \
      s1.rad1.releases="0621,0622,0623,0624,0625" \
      s1.rad1.license="/opt/rad1/licenses"
