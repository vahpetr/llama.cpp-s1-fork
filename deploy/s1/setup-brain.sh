#!/usr/bin/env bash
# setup-brain.sh - one command for the s1 brain (Ryzen AI Max+ 395 / Strix Halo, 128 GB): checks the host, downloads and
# verifies the weights, pulls the image, starts the compose file and smoke-tests it. Idempotent: re-run it any time, finished
# steps are skipped (a downloaded file is re-hashed only if its size or mtime changed).
#
#   deploy/s1/setup-brain.sh                    # Radiance 1M by default
#   BRAIN_CTX=256k deploy/s1/setup-brain.sh     # native Radiance 256k
#   BRAIN_MODEL=qwen38 deploy/s1/setup-brain.sh # GGUF 1M
#   BRAIN_CTX=524k deploy/s1/setup-brain.sh     # 524k context (fits GTT 104 GiB)
#   BRAIN_MODEL=qwen4 deploy/s1/setup-brain.sh  # native Qwen4-35B-A3B, vision on, optional QWEN4_MTP=1
#   deploy/s1/setup-brain.sh --dry-run          # print every step and size, change nothing
#   deploy/s1/setup-brain.sh --only download    # or --only up
#
# Env: MODELS_DIR (default deploy/s1/models), SLOTS_DIR (default deploy/s1/slots), LLAMA_S1_IMAGE (default the prebuilt image),
# BUILD=1 to build the image from this tree instead of pulling it. Why these weights: docs/s1/WEIGHTS.md.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../setup-common.sh
source "$HERE/../setup-common.sh"

usage() { sed -n '2,/^set -/ { /^set -/!p; }' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
parse_args "$@"
[ "$ONLY" = encode ] && die "the brain has no encode step (--only download | up)"

# [TAG_S1_RAD_DEFAULT] Keep the pre-existing 524k command on its GGUF profile.
BRAIN_CTX="${BRAIN_CTX:-1m}"
if [[ $BRAIN_CTX == 524k ]]; then BRAIN_MODEL=${BRAIN_MODEL:-qwen38}; fi
BRAIN_MODEL=${BRAIN_MODEL:-radiance}
if [[ $BRAIN_MODEL == radiance ]]; then
    source "$HERE/setup-radiance.sh"
    rad_setup
    exit 0
fi
PORT=8000
case "$BRAIN_CTX" in
    1m)   COMPOSE="$HERE/docker-compose.brain-1m.yml";   CONTAINER=llama-s1-brain-1m;   NEED_GTT_MIB=110592
          EXPECT="GTT 104 538 MiB after load on v73, peak 105 364 MiB over a full 1M fill; cold fill 0 -> 1M 26.60 min on v73; prefill 642.0 t/s on a cold 32k prompt" ;;
    524k) COMPOSE="$HERE/docker-compose.brain-524k.yml"; CONTAINER=llama-s1-brain-524k; NEED_GTT_MIB=98000
          EXPECT="the 524k profile has no v73 measurements" ;;
    *) die "BRAIN_CTX must be 1m or 524k" ;;
esac
sparse_profile=0
case "$BRAIN_MODEL" in
    qwen38)
        if [ "$BRAIN_CTX" = 1m ]; then
            sparse_profile=1
            sparse_bar_mib=109216
            sparse_margin_mib=1024
            # Compare the driver's measured total with the bar plus its margin.
            NEED_GTT_MIB=$(( sparse_bar_mib + sparse_margin_mib ))
        fi
        ;;
    qwen4)
        COMPOSE="$HERE/docker-compose.brain-qwen4-1m.yml"
        CONTAINER=llama-s1-brain-qwen4
        ctx=1048576
        [ "$BRAIN_CTX" = 524k ] && ctx=525312
        export QWEN4_CTX="${QWEN4_CTX:-$ctx}"
        export QWEN4_VISION="${QWEN4_VISION:-1}"
        export QWEN4_MTP="${QWEN4_MTP:-0}"
        [[ "$QWEN4_CTX" =~ ^[1-9][0-9]*$ ]] || die "QWEN4_CTX must be a positive token count"
        [[ "$QWEN4_VISION" =~ ^[01]$ && "$QWEN4_MTP" =~ ^[01]$ ]] || die "QWEN4_VISION and QWEN4_MTP must each be 0 or 1"
        PORT="${QWEN4_PORT:-8000}"
        EXPECT="native Qwen4, one slot of $QWEN4_CTX tokens, vision=$QWEN4_VISION MTP=$QWEN4_MTP"
        ;;
    *) die "BRAIN_MODEL must be radiance, qwen38 or qwen4" ;;
esac
MODELS_DIR=$(realpath -m -- "${MODELS_DIR:-$HERE/models}")
export MODELS_DIR
SLOTS_DIR=$(realpath -m -- "${SLOTS_DIR:-$HERE/slots}")
export SLOTS_DIR
if [ "${BUILD:-0}" = 1 ]; then
    # Keep local builds separate from the published image tag.
    LLAMA_S1_IMAGE="${LLAMA_S1_IMAGE:-llama-s1:local}"
fi
export LLAMA_S1_IMAGE="${LLAMA_S1_IMAGE:-vahpetr/llama-cpp-s1-fork:v84}"

# ---- weights, sha256 as published on Hugging Face (LFS oid) and checked against my local files, as of 2026-10-10 ----------
# Target: mradermacher's imatrix Q4_K_M of orcarouter/Qwen3.8-Flash-Next-Uncensored, published as 3 parts to concatenate.
REPO_T=mradermacher/Qwen3.8-Flash-Next-Uncensored-i1-GGUF
TARGET=Qwen3.8-Flash-Next-Uncensored.i1-Q4_K_M.gguf
TARGET_SHA=9a3af985dcc9ae3f05b5f6ff93d5df25da8bc07e0be1e44d553806d990c97a82    # the concatenated file, 119 150 723 360 B
PARTS=(part1of3 part2of3 part3of3)
PART_SIZE=(39728447488 39728447488 39693828384)
PART_SHA=(fe0b81d46ab598a3850405d038f938c4045b5795d9eca0f6a935dafe134cc601
          c68de61a2d26d5c1ca0695d92a60d8118411610639dacfbaf7bbe495b7598314
          103f1595d32979fe87a22a45817c8773dcbb4cd9dec9017ae729394416b50ce2)
# Vision projector (static repo).
REPO_V=mradermacher/Qwen3.8-Flash-Next-Uncensored-GGUF
MMPROJ=Qwen3.8-Flash-Next-Uncensored.mmproj-f16.gguf
MMPROJ_SHA=4fee3582716fe691461576402f178882963e428ca9cbcc84dfeac9c53ebc1ae3; MMPROJ_SIZE=904004352
# MTP draft head, exported from the official checkpoint.
REPO_D=dzannotti/Qwen3.8-Flash-Next-MTP-GGUF
DRAFT=Qwen3.8-Flash-Next-MTP-Q4_K_M.gguf
DRAFT_SHA=1f2a6991237d5412c9582b654e89e3aaa5a0fd33206d2b6d1813b15c475f4c02; DRAFT_SIZE=2622313344

# ---- 1. prerequisites ----------------------------------------------------------------------------------------------------
log "prerequisites ($BRAIN_MODEL $BRAIN_CTX profile, models in $MODELS_DIR)"
check_docker
want download && find_hf
command -v curl >/dev/null || die "curl is missing"
if (( sparse_profile )) && want up && [ -z "${LLAMA_GTT_USED_PATH:-}" ]; then
    # The same counter can appear under both PCI and DRM. Count each GPU once.
    counter=
    for path in /sys/bus/pci/drivers/amdgpu/*/mem_info_gtt_used /sys/class/drm/card*/device/mem_info_gtt_used; do
        [ -r "$path" ] || continue
        if [ -z "$counter" ]; then
            counter="$path"
        elif ! [ "$path" -ef "$counter" ]; then
            die "multiple AMD GPUs: set LLAMA_GTT_USED_PATH to the selected device's mem_info_gtt_used"
        fi
    done
fi
check_gtt "$NEED_GTT_MIB" "${LLAMA_GTT_USED_PATH:-}"
if [ "$GTT_TOTAL_MIB" -gt 0 ]; then
    if (( sparse_profile )); then
        # Sparse KV also checks the physical host reserve before committing a step.
        bar=$(( GTT_TOTAL_MIB - sparse_margin_mib ))
        if [ "$bar" -gt "$sparse_bar_mib" ]; then bar=$sparse_bar_mib; fi
    else
        bar=$(( GTT_TOTAL_MIB - 3424 ))
    fi
    [ "$bar" -gt 0 ] || die "GTT is below the admission margin for this profile"
    export LLAMA_GTT_ADMISSION_MIB="$bar"
    info "GTT admission bar for this host: $LLAMA_GTT_ADMISSION_MIB MiB"
fi
export LLAMA_GTT_USED_PATH="${LLAMA_GTT_USED_PATH:-${GTT_USED_PATH:-}}"
if (( sparse_profile )) && want up; then
    # The Vulkan sparse allocator reads this environment variable independently of server admission.
    if [[ ! "$LLAMA_GTT_USED_PATH" =~ ^/sys/.*/mem_info_gtt_used$ || ! -r "$LLAMA_GTT_USED_PATH" ]] ||
       ! grep -qxE '[0-9]+' "$LLAMA_GTT_USED_PATH"; then
        die "1M sparse KV requires a readable GPU counter. Set LLAMA_GTT_USED_PATH (deploy/README.md)."
    fi
    info "sparse KV counter: $LLAMA_GTT_USED_PATH"
fi
weight_files=("$TARGET" "$MMPROJ" "$DRAFT")
if [ "$BRAIN_MODEL" = qwen4 ]; then
    # These are independent GGUF shards. llama-server opens all three from the first filename.
    repo=ggml-org/Qwen4-35B-A3B-GGUF
    rev=06c1bf24df22f0045948928730f4ac8169a81f30
    model_dir="$MODELS_DIR/qwen4-35b-a3b"
    weight_files=()
    hashes=()
    need=0
    while read -r kind size sha file; do
        [ "$kind" = vision ] && [ "$QWEN4_VISION" = 0 ] && continue
        [ "$kind" = mtp ] && [ "$QWEN4_MTP" = 0 ] && continue
        weight_files+=("qwen4-35b-a3b/$file")
        hashes+=("$sha")
        [ -f "$model_dir/$file" ] || need=$(( need + size ))
    done <<'WEIGHTS'
target 10948032 3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
target 27989660224 5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634 Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf
target 4897230240 70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7 Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf
vision 614194208 a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491 mmproj-Qwen4-35B-A3B-Q8_0.gguf
mtp 1069870752 8dd9648352fd1f95c83998acac8850aa993dc24ced00209708212c1aa08a35a1 mtp-Qwen4-35B-A3B-Q4_0.gguf
WEIGHTS
    if want download; then
        check_disk "$model_dir" "$need"
        log "Qwen4 weights at $rev"
        for i in "${!weight_files[@]}"; do
            file="$MODELS_DIR/${weight_files[$i]}"
            if [ "$DRY_RUN" = 0 ] && [ -f "$file" ] && sha_ok "$file" "${hashes[$i]}"; then
                info "ok: ${file##*/}"
                continue
            fi
            run "$HF" download "$repo" "${file##*/}" --revision "$rev" --local-dir "$model_dir"
            [ "$DRY_RUN" = 1 ] || sha_ok "$file" "${hashes[$i]}" || die "$file failed its sha256 check"
        done
    fi
elif want download; then
    # the biggest moment: the concatenated file grows while one 40 GB part still sits next to it
    need=0
    [ -f "$MODELS_DIR/$TARGET" ] || need=$(( 119150723360 + 39728447488 ))
    [ -f "$MODELS_DIR/$MMPROJ" ] || need=$(( need + MMPROJ_SIZE ))
    [ -f "$MODELS_DIR/$DRAFT" ] || need=$(( need + DRAFT_SIZE ))
    check_disk "$MODELS_DIR" "$need"
    log "weights"
    if [ -f "$MODELS_DIR/$TARGET" ] && [ ! -f "$MODELS_DIR/$TARGET.assembling" ] && [ "$DRY_RUN" = 0 ] \
        && sha_ok "$MODELS_DIR/$TARGET" "$TARGET_SHA"; then
        info "ok: $TARGET"
    else
        # Assemble part by part: download part k, check it, append it, delete it. Peak disk = the file + one part.
        # Resumable: the file is cut back to the last complete part boundary before the next part is appended.
        run touch "$MODELS_DIR/$TARGET.assembling"
        done_bytes=0
        for k in 0 1 2; do
            part="$TARGET.${PARTS[$k]}"
            end=$(( done_bytes + PART_SIZE[k] ))
            have=0; [ -f "$MODELS_DIR/$TARGET" ] && have=$(stat -c %s "$MODELS_DIR/$TARGET")
            if [ "$have" -ge "$end" ]; then
                info "ok: ${PARTS[$k]} already appended"
                [ -f "$MODELS_DIR/$part" ] && run rm -f "$MODELS_DIR/$part" "$MODELS_DIR/$part.sha256-ok"
            else
                fetch "$REPO_T" "$part" "${PART_SHA[$k]}" "${PART_SIZE[$k]}" "$MODELS_DIR"
                if [ "$DRY_RUN" = 0 ]; then
                    [ -f "$MODELS_DIR/$TARGET" ] || : > "$MODELS_DIR/$TARGET"
                    truncate -s "$done_bytes" "$MODELS_DIR/$TARGET"
                fi
                info "append ${PARTS[$k]}"
                if [ "$DRY_RUN" = 0 ]; then cat "$MODELS_DIR/$part" >> "$MODELS_DIR/$TARGET"; fi
                run rm -f "$MODELS_DIR/$part" "$MODELS_DIR/$part.sha256-ok"
            fi
            done_bytes=$end
        done
        if [ "$DRY_RUN" = 0 ]; then
            sha_ok "$MODELS_DIR/$TARGET" "$TARGET_SHA" || die "$TARGET failed its sha256 check; delete it and re-run"
        fi
        run rm -f "$MODELS_DIR/$TARGET.assembling"
    fi
    fetch "$REPO_V" "$MMPROJ" "$MMPROJ_SHA" "$MMPROJ_SIZE" "$MODELS_DIR"
    fetch "$REPO_D" "$DRAFT" "$DRAFT_SHA" "$DRAFT_SIZE" "$MODELS_DIR"
fi

# ---- 3. image, start, smoke ----------------------------------------------------------------------------------------------
if want up; then
    log "image $LLAMA_S1_IMAGE"
    if [ "${BUILD:-0}" = 1 ]; then
        info "building the standalone s1-server target from this tree (.devops/vulkan.Dockerfile)"
        run docker compose -f "$COMPOSE" build
    elif ! docker image inspect "$LLAMA_S1_IMAGE" >/dev/null 2>&1; then
        run docker pull "$LLAMA_S1_IMAGE" || die "pull failed; build it instead: BUILD=1 $0"
    else
        info "present"
    fi
    check_vulkan "$LLAMA_S1_IMAGE"
    for f in "${weight_files[@]}"; do
        [ "$DRY_RUN" = 1 ] || [ -f "$MODELS_DIR/$f" ] || die "missing $MODELS_DIR/$f (run without --only up first)"
    done
    log "start ($COMPOSE)"
    slot_profile="brain-$BRAIN_CTX"
    if [ "$BRAIN_MODEL" = qwen4 ]; then
        slot_profile="qwen4-$QWEN4_CTX-v$QWEN4_VISION-mtp$QWEN4_MTP"
    fi
    (umask 077; run mkdir -p "$SLOTS_DIR/v84/$slot_profile")
    if [ "$DRY_RUN" = 0 ] && docker ps --format '{{.Names}}' | grep -qE '^llama-s1-(brain|hands)' \
        && ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
        warn "another llama-s1 container is running; two model loads on one GPU run the box out of memory"
        die "stop it first: docker ps"
    fi
    run docker compose -f "$COMPOSE" up -d
    info "expected: $EXPECT"
    if [ "$DRY_RUN" = 0 ]; then
        # Probe this server directly, including when its published port is bound to a specific interface.
        wait_health 8000 900 docker exec "$CONTAINER"
        smoke 8000 docker exec "$CONTAINER"
    fi
    addr="${LLAMA_S1_BIND:-127.0.0.1}"
    if [ "$BRAIN_MODEL" = qwen4 ]; then addr="${QWEN4_BIND:-127.0.0.1}"; fi
    log "done - webui at http://$addr:$PORT/ , logs: docker logs -f $CONTAINER"
fi
