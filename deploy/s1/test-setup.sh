#!/usr/bin/env bash
# [TAG_S1_RAD_DEFAULT] Offline routing. Does not download, start a server or use a GPU.
set -euo pipefail
cd "$(dirname "$0")"
unset BRAIN_CTX BRAIN_MODEL BUILD LLAMA_S1_IMAGE LLAMA_S1_LONG_IMAGE RAD_MODEL RENDER_GID
unset MODELS_DIR SLOTS_DIR
export LC_ALL=C
plan() {
    local expected=$1
    shift
    local output
    output=$(env "$@" ./setup-brain.sh --dry-run 2>&1) || { echo "$output" >&2; return 1; }
    grep -Fq -- "$expected" <<<"$output"
    if [[ $expected == *radiance* ]]; then
        grep -Fq 'qwen3.8-next-flash-uncensored-iqr-v4.rad' <<<"$output"
        if [[ $expected == *-context-* ]]; then
            grep -Fq 'llama-cpp-s1-fork:v84-long-r1' <<<"$output"
        else
            grep -Eq 'llama-cpp-s1-fork:v84$' <<<"$output"
        fi
    fi
}
plan docker-compose.qwen38-context-radiance-uncensored.yml
plan docker-compose.qwen38-radiance-uncensored.yml BRAIN_CTX=256k
plan docker-compose.brain-1m.yml BRAIN_MODEL=qwen38
plan docker-compose.brain-524k.yml BRAIN_CTX=524k
plan docker-compose.brain-qwen4-1m.yml BRAIN_MODEL=qwen4
if BRAIN_CTX=512k ./setup-brain.sh --dry-run >/dev/null 2>&1; then exit 1; fi
echo 'Default, four alternatives and unsupported context passed'
