#!/usr/bin/env bash
# [TAG_S1_RAD_DEFAULT] Sourced by setup-brain.sh after argument parsing.
rad_setup() {
    local ctx release image name repo revision digest size root config_sha slug port=8000
    local existing spec actual available swap gtt
    local -a compose
    case "$BRAIN_CTX" in
        1m)
            ctx=1048576
            release=v84-long-r1
            slug=qwen38-context-radiance-uncensored
            config_sha=47939795ad6b06ea6ef540df05bfc193a066588bbc715ab93655b6c701347d9a
            image="${LLAMA_S1_LONG_IMAGE:-docker.io/vahpetr/llama-cpp-s1-fork:v84-long-r1}"
            export LLAMA_S1_LONG_IMAGE="$image"
            ;;
        256k)
            ctx=262144
            release=v84
            slug=qwen38-radiance-uncensored
            config_sha=772280e1e6127ce04031e37a5be8a79abafd95af1bcae62285da82ed9aa2138d
            image="${LLAMA_S1_IMAGE:-docker.io/vahpetr/llama-cpp-s1-fork:v84}"
            export LLAMA_S1_IMAGE="$image"
            ;;
        *) die "Radiance BRAIN_CTX must be 1m or 256k" ;;
    esac
    root="$(cd "$HERE/../radiance" && pwd)"
    name=qwen3.8-next-flash-uncensored-iqr-v4.rad
    repo=StillDeadcode/qwen3.8-next-flash-uncensored-iqr-v4
    revision=f2a1cd87884dd2df2787c7d9efb8005b13f6a6da
    digest=9de65002f36036fa10475b4e9634ec19a219b1f67f2fcacc31f394f81f6bb611
    size=121678372864
    export RAD_MODEL
    RAD_MODEL=$(realpath -m -- "${RAD_MODEL:-${MODELS_DIR:-$HERE/models}/$name}")
    log "Qwen3.8 Flash-Next Uncensored Radiance, $ctx tokens, $release"
    if [[ ! -e $RAD_MODEL ]] && want download; then
        [[ ${RAD_MODEL##*/} == "$name" ]] || die "RAD_MODEL must point to an existing file or end in $name"
        check_disk "${RAD_MODEL%/*}" "$size"
        find_hf
        run "$HF" download "$repo" "$name" --revision "$revision" --local-dir "${RAD_MODEL%/*}"
    fi
    if (( DRY_RUN )); then
        info "check SHA-256 $digest  $RAD_MODEL"
    else
        [[ -f $RAD_MODEL && $(stat -c %s "$RAD_MODEL") == "$size" ]] || die "missing or incomplete $RAD_MODEL"
        sha_ok "$RAD_MODEL" "$digest" || die "wrong model digest"
    fi
    if ! want up; then return; fi

    check_docker
    export RENDER_GID
    if (( DRY_RUN )); then
        RENDER_GID=${RENDER_GID:-1000}
    else
        [[ -c /dev/kfd && -c /dev/dri/renderD128 ]] || die "KFD and renderD128 are required"
        RENDER_GID=$(stat -c %g /dev/dri/renderD128)
        [[ $RENDER_GID == "$(stat -c %g /dev/kfd)" ]] || die "check KFD and render device permissions"
    fi
    compose=(docker compose -f "$root/docker-compose.$slug.yml")
    echo "$config_sha  $root/$slug.yaml" | sha256sum --strict -c -
    run "${compose[@]}" config --quiet
    if [[ ${BUILD:-0} == 1 ]]; then
        [[ $image == llama-s1:* ]] || die "use a local llama-s1: tag for a source build"
        run docker build --platform linux/amd64 --target "s1-$release" -t "$image" \
            -f "$HERE/../../.devops/vulkan.Dockerfile" "$HERE/../.."
    elif [[ $image != llama-s1:* ]]; then
        run docker pull --platform linux/amd64 "$image"
    fi
    if (( !DRY_RUN )); then
        existing=$("${compose[@]}" ps -aq server)
        if [[ -n $existing ]]; then
            spec=$("${compose[@]}" config --hash=server)
            actual=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.config-hash"}}' "$existing")
            [[ $actual == "${spec##* }" && $(docker inspect -f '{{.Image}}' "$existing") == \
                "$(docker image inspect -f '{{.Id}}' "$image")" ]] || die "existing project differs, inspect before changing it"
        fi
        if [[ -z $existing || $(docker inspect -f '{{.State.Running}}' "$existing") != true ]]; then
            [[ -z $(docker ps --filter publish="$port" -q) ]] || die "port $port is already published, drain and stop the previous service"
            check_gtt 106496
            [[ -n ${GTT_USED_PATH:-} ]] || die "could not read amdgpu GTT usage"
            read -r gtt < "$GTT_USED_PATH"
            available=$(awk '/^MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
            swap=$(awk '/^SwapFree:/ {print int($2/1024)}' /proc/meminfo)
            [[ $gtt =~ ^[0-9]+$ && $available =~ ^[0-9]+$ && $swap =~ ^[0-9]+$ ]] ||
                die "incomplete host memory counters"
            local minimum=106496 freeplus
            if [[ $release == v84-long-r1 ]]; then
                minimum=102400
                freeplus=$(awk '
                  $1 ~ /^(MemFree|Active\(file\)|Inactive\(file\)|SReclaimable):$/ && $2 ~ /^[0-9]+$/ && $3 == "kB" {
                      count[$1]++
                      sum += $2
                  }
                  END {if (length(count)!=4) exit 1; for (i in count) if(count[i]!=1) exit 1; print int(sum/1024)}
                ' /proc/meminfo) || die "missing reclaimable memory counters"
                (( freeplus >= 114688 )) || die "less than 112 GiB of free and reclaimable memory"
                awk '$1=="full" && $2 ~ /^avg10=[0-9]+[.][0-9]+$/ {split($2,a,"="); if (a[2]+0 < 10) ok=1} END{exit !ok}' \
                    /proc/pressure/memory || die "memory pressure too high or unknown"
            fi
            (( GTT_TOTAL_MIB >= 106496 && gtt <= 256 * 1048576 && available >= minimum && swap >= 9216 )) ||
                die "insufficient headroom, check the idle GPU, available RAM and free swap"
        fi
    fi
    run "${compose[@]}" up -d --no-recreate --pull never --wait --wait-timeout 420
    run curl -q --noproxy '*' -fsS --max-time 10 "http://127.0.0.1:$port/health"
    if (( !DRY_RUN )); then
        python3 -IB - "$ctx" <<'PY'
import http.client
import json
import sys
conn = http.client.HTTPConnection('127.0.0.1', 8000, timeout=10)
def get(path):
    conn.request('GET', path)
    response = conn.getresponse()
    if response.status != 200:
        raise SystemExit(f'{path} returned {response.status}')
    return json.load(response)
props = get('/props')
model, = get('/v1/models')['data']
if (model['id'] != 'flashnext' or model['max_model_len'] != int(sys.argv[1]) or
        props['total_slots'] != 1 or props['endpoint_slots'] is not False or
        props['default_generation_settings']['n_ctx'] != int(sys.argv[1])):
    raise SystemExit("unexpected API model, context or slot settings")
PY
    fi
    info "UI http://127.0.0.1:$port/ and API model flashnext"
    info "after draining clients, stop with docker compose -f $root/docker-compose.$slug.yml down"
}
