# [TAG_RAD1_V86] Linux amd64 v84-long-r1. Keep the existing GGUF entry point.
FROM docker.io/vahpetr/llama-cpp-s1-fork@sha256:9be1a1ef6cb84c95bed3d5dbdd880860aafcbb37fd8689a17f0daf2cb29d7aca
COPY --chown=0:0 rad1/ /opt/rad1/
LABEL org.opencontainers.image.version="ffb9df672-s1-v86" \
      org.opencontainers.image.created="2027-01-01T00:24:00Z" \
      org.opencontainers.image.source="https://github.com/vahpetr/llama.cpp-s1-fork" \
      org.opencontainers.image.url="https://github.com/vahpetr/llama.cpp-s1-fork" \
      s1.rad1.platform="gfx1151" \
      s1.rad1.releases="0621,0622,0623,0624,0625,0628,0629,0631,0632" \
      s1.rad1.fork.base="7d9588f0ff18db3b942e73a6158f57f7339aefa8" \
      s1.rad1.license="/opt/rad1/licenses" \
      s1.rad1.history="opt-in" \
      s1.rad1.hip-graphs="off"
