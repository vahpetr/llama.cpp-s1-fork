#!/bin/sh
# hfget.sh -- fetch a Hugging Face repo with only curl and jq.
#
# The engine and its tooling do not depend on Python, so `huggingface-cli` is not assumed. The API
# returns a JSON file listing and every file has a stable resolve/ URL.
#
#   scripts/hfget.sh <repo-id> [dest-dir] [revision]
#
# Set HF_TOKEN for a gated or private repo. Re-running resumes: a file whose local size matches the
# listing is skipped and a short one is continued with `curl -C -`.
#
# A changed file is fetched again even at the same size. A complete run records each file's content
# key (the LFS sha256, or the size for a small file) in <dest>/.hfget-manifest, and a later run
# compares the listing against it. The manifest is written only when every file arrived, so its
# presence means the directory is a complete copy of some revision. An LFS file's key is verified:
# the download is hashed and compared against the oid the listing claims before the file is kept,
# so the hub cannot hand back one file for another and a resumed transfer cannot splice into a
# plausible size.
#
# A file whose listed name would land outside the destination -- absolute, carrying a `..`
# segment, holding control characters, or naming hfget's own manifest -- is not a repo listing:
# the whole listing is refused. Skipping such an entry silently would leave a directory that
# reads as complete and is not.
#
# Exit status: 0 complete; 3 nothing on disk was changed (the listing could not be read, or what is
# still to fetch does not fit), so a complete earlier copy is intact; anything else, a transfer
# failed and a file may be partial (re-run to resume). `radiance --model <repo-id>` serves the
# earlier copy on 3 and refuses on the rest.
#
# Duplicate weight formats are skipped: when the listing holds any .safetensors, other weight
# formats (pickle .bin, ONNX, GGUF, ...) are not fetched. A .pth is a duplicate only when it is the
# model's own weights again (`pytorch_model*.pth`, `consolidated*.pth`); any other is a part the
# safetensors do not hold (Fish Audio drama-3's codec.pth) and is fetched, as the checkpoint reader
# reads it (core/format/torch_zip.h).
#
# HFGET_JOBS concurrent transfers, default 4. These are long sequential reads: a few streams
# saturate the link and more only make the destination seek.
set -e

# Validate HF_TOKEN before passing it to curl -K (config-file directive injection guard).
validate_token() {
    if [ -n "${HF_TOKEN:-}" ]; then
        _cr=$(printf '\r')
        _nl=$(printf '\nX'); _nl=${_nl%X}
        _tab=$(printf '\t')
        case "$HF_TOKEN" in
            *'"'*|*'\'*|*"$_cr"*|*"$_nl"*|*"$_tab"*)
                echo "hfget: HF_TOKEN contains invalid characters" >&2
                exit 2;;
        esac
    fi
}

# Run curl without exposing HF_TOKEN in process argv, restricting protocol to HTTPS and disabling globbing.
hf_curl() {
    validate_token
    if [ -n "${HF_TOKEN:-}" ]; then
        printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" \
            | curl --proto =https --proto-redir =https --globoff -K - "$@"
    else
        curl --proto =https --proto-redir =https --globoff "$@"
    fi
}

# ---- child mode: one file, named by "<size><tab><oid><tab><path>" in $1, everything else inherited.
# Size comes first because a non-LFS file has no oid and busybox `xargs -I` strips leading blanks,
# so a line starting with an empty oid field would arrive one tab short.
# sh cannot export a function, so each file is a re-entry of this script under `xargs -P`.
if [ -n "$HFGET_CHILD" ]; then
    size=${1%%	*}; rest=${1#*	}; oid=${rest%%	*}; path=${rest#*	}
    case "$size" in
        ""|*[!0-9]*)
            echo "hfget: invalid size '$size' for '$path'" >&2
            exit 1;;
    esac
    # The parent has vetted every name; this holds anyway, because $out is written straight
    # from it and an escape writes outside the directory the operator named. The `*/..` arm
    # closes the trailing-segment gap (../.. is the prefix arm, a/../b the interior one), and
    # the quoted `?` is literal, where a bare one would be the single-character wildcard.
    _clean_path=$(printf '%s' "$path" | tr -d '[:cntrl:]')
    if [ "$_clean_path" != "$path" ]; then
        echo "hfget: refusing a file name with control characters" >&2
        exit 1
    fi
    case "$path" in
        ""|/*|*/|.|..|../*|*/../*|*/..|*'#'*|*'?'*|.hfget-manifest*|*/.hfget-manifest*)
            echo "hfget: refusing a file named '$path', which does not land inside the destination" >&2
            exit 1;;
    esac
    key=${oid:-$size}                                  # LFS: sha256, non-LFS: size
    out=$HFGET_DEST/$path
    if [ -L "$out" ]; then
        echo "hfget: refusing to write through symlink '$out'" >&2
        exit 1
    fi
    man=${HFGET_MAN_IN:-$HFGET_DEST/.hfget-manifest}
    rec=""; [ -f "$man" ] && rec=$(p="$path" awk -F'\t' '$2==ENVIRON["p"]{print $1; exit}' "$man")
    resume=0
    if [ -f "$out" ]; then
        cur=$(stat -c %s "$out")
        if [ "$cur" = "$size" ]; then
            if [ -z "$rec" ] || [ "$rec" = "$key" ]; then  # warm: size ok AND content-key matches (or unrecorded)
                echo "  = $path"
                printf '%s\t%s\n' "$key" "$path" >> "$HFGET_MAN_OUT"
                exit 0
            fi
            rm -f "$out"                               # same size, new content: resume is size-based, so start fresh
            echo "  ~ $path (same size, new content)"
        elif [ "$cur" -gt "$size" ]; then
            rm -f "$out"                               # remote shrunk: -C - would trigger HTTP 416
            echo "  ~ $path (shrunk from $cur to $size, refetching)"
        elif [ -z "$oid" ]; then
            rm -f "$out"                               # non-LFS has no hash to validate a spliced resume
            echo "  ~ $path (changed non-LFS $cur -> $size, refetching)"
        else
            resume=1
            echo "  + $path (resuming at $cur of $size)"
        fi
    else
        echo "  > $path"
    fi
    mkdir -p "$(dirname "$out")"
    if [ -L "$out" ]; then
        echo "hfget: refusing to write through symlink '$out'" >&2
        exit 1
    fi
    url_path=$(printf '%s' "$path" | jq -Rr 'split("/") | map(@uri) | join("/")')
    if [ "$resume" -eq 1 ]; then
        hf_curl -sSL --fail --retry 5 --retry-delay 5 --retry-all-errors -C - \
                -o "$out" -- "https://huggingface.co/$HFGET_REPO/resolve/$HFGET_REV/$url_path"
    else
        hf_curl -sSL --fail --retry 5 --retry-delay 5 --retry-all-errors \
                -o "$out" -- "https://huggingface.co/$HFGET_REPO/resolve/$HFGET_REV/$url_path"
    fi
    got=$(stat -c %s "$out")
    [ "$got" = "$size" ] || { echo "hfget: $path is $got bytes, listing says $size" >&2; exit 1; }
    # An LFS name carries the sha256 the hub claims. Believe it only after computing it: the
    # size check alone would take a swapped file at the same length, and a spliced resume at a
    # resumed length. A mismatch deletes the file -- a fresh transfer is the only repair -- and
    # nothing reaches the manifest.
    if [ -n "$oid" ]; then
        got=$(sha256sum "$out" | awk '{print $1}')
        [ "$got" = "${oid#sha256:}" ] || {
            echo "hfget: $path hashes to $got, the listing claims ${oid#sha256:}" >&2
            rm -f "$out"
            exit 1; }
    fi
    printf '%s\t%s\n' "$key" "$path" >> "$HFGET_MAN_OUT"
    exit 0
fi

# ---- parent ------------------------------------------------------------------------------------
repo=$1
[ -n "$repo" ] || { echo "usage: hfget.sh <repo-id> [dest-dir] [revision]" >&2; exit 2; }
case "$repo" in
    */*/*|/*|*/|.|..|*..*|*[!A-Za-z0-9._/-]*)
        echo "hfget: invalid repo-id '$repo'" >&2; exit 2;;
    */*) ;;
    *) echo "hfget: repo-id must be owner/name, got '$repo'" >&2; exit 2;;
esac
dest=${2:-$HOME/models/$repo}
rev=${3:-main}
case "$rev" in
    ""|/*|*/|.|..|*..*|*[!A-Za-z0-9._/-]*)
        echo "hfget: invalid revision '$rev'" >&2; exit 2;;
esac
jobs=${HFGET_JOBS:-4}
case "$jobs" in
    ""|*[!0-9]*|0) echo "hfget: invalid HFGET_JOBS '$jobs'" >&2; exit 2;;
esac
validate_token
command -v jq >/dev/null || { echo "hfget: jq is required" >&2; exit 2; }
command -v curl >/dev/null || { echo "hfget: curl is required" >&2; exit 2; }
command -v sha256sum >/dev/null || { echo "hfget: sha256sum is required to verify LFS files" >&2; exit 2; }

hdr="" list="" man_tmp=""
cleanup() { rm -f "$hdr" "$list" "$man_tmp"; }
trap cleanup EXIT
trap 'cleanup; exit 130' INT
trap 'cleanup; exit 143' TERM

echo "hfget: listing $repo@$rev"
# The listing is paginated (fifty entries per page, next page in a `Link: ...; rel="next"`
# header). Reading only the first page would silently yield an incomplete checkpoint whose files
# all pass the size check, so follow the cursor until there is no next link.
api="https://huggingface.co/api/models/$repo/tree/$rev?recursive=true&expand=true"
listing='[]'
page=0
while [ -n "$api" ]; do
    hdr=$(mktemp "${TMPDIR:-/tmp}/hfhdr.XXXXXX")
    # Report a failed request here rather than letting set -e exit silently with curl's status;
    # exit 3, since nothing has been written yet.
    st=0
    body=$(hf_curl -sSL --fail-with-body -D "$hdr" -- "$api") || st=$?
    [ "$(printf '%s' "$body" | jq -r 'type' 2>/dev/null)" = "array" ] || {
        rm -f "$hdr"; hdr=""
        echo "hfget: listing $repo@$rev failed (curl exit $st)" >&2
        [ -n "$body" ] && {
            echo "hfget: $(printf '%s' "$body" | jq -r '.error // .message // .' 2>/dev/null)" >&2
            echo "hfget: a gated or private repo needs HF_TOKEN in the environment" >&2; }
        exit 3; }
    listing=$(printf '%s\n%s' "$listing" "$body" | jq -s 'add')
    api=$(tr -d '\r' < "$hdr" | awk '
        tolower($0) ~ /^link:[[:space:]]*/ {
            sub(/^[^:]*:[[:space:]]*/, "")
            n = split($0, parts, ",")
            for (i = 1; i <= n; i++) {
                if (parts[i] ~ /;[[:space:]]*rel=("next"|next)([[:space:];]|$)/) {
                    if (match(parts[i], /<[^>]+>/)) {
                        print substr(parts[i], RSTART + 1, RLENGTH - 2)
                        exit
                    }
                }
            }
        }')
    rm -f "$hdr"; hdr=""
    if [ -n "$api" ]; then
        case "$api" in
            https://huggingface.co/*) ;;
            *) echo "hfget: refusing pagination Link to non-HuggingFace URL" >&2; exit 1;;
        esac
    fi
    page=$((page + 1))
    [ "$page" -gt 200 ] && { echo "hfget: listing did not terminate after 200 pages" >&2; exit 1; }
done
echo "hfget: $page page(s) of listing"
# A file name that does not land inside the destination is not a listing oddity: an absolute
# path, a `..` segment, a control character (a tab splices one entry into two fields of the
# transfer list), a `#` or `?` (curl ends the path there and requests the fragment- or query-
# stripped object, which for a listing chosen to match is a real object with the listed size
# and oid -- the bytes arrive, the name never asked for lands, and no check can tell), or a
# name shadowing hfget's own manifest, which the next run would read back as its record of
# verified content. Name the entry and stop; skipping silently would leave a directory that
# reads as complete and is not.
bad=$(printf '%s' "$listing" | jq -r '[.[] | select(.type == "file")
       | select((.path | test("(^/|(^|/)\\.\\.(/|$))"))
             or (.path | test("[[:cntrl:]]"))
             or (.path | test("[#?]"))
             or (.path | test("(^|/)[.]hfget-manifest")))] | map(.path) | join(", ")')
[ -n "$bad" ] && { echo "hfget: the listing names '$bad', which does not land inside the destination" >&2; exit 1; }
bad_size=$(printf '%s' "$listing" | jq -r '[.[] | select(.type == "file")
       | select((.size | type) != "number" or .size < 0 or (.size != (.size | floor)))]
       | map(.path) | join(", ")')
[ -n "$bad_size" ] && { echo "hfget: the listing has invalid size for '$bad_size'" >&2; exit 1; }
have_st=$(printf '%s' "$listing" | jq '[.[] | select(.path | endswith(".safetensors"))] | length')
sel='.[] | select(.type == "file")'
[ "$have_st" -gt 0 ] && sel="$sel"' | select((.path | test("\\.(bin|msgpack|h5|onnx|onnx_data|gguf|rad)$") or test("(^|/)(pytorch_model|consolidated)[^/]*\\.pth$")) | not)'

list=$(mktemp "${TMPDIR:-/tmp}/hfget.XXXXXX")
printf '%s' "$listing" | jq -r "$sel"' | "\(.size)\t\(.lfs.oid // "")\t\(.path)"' > "$list"

n=$(wc -l < "$list")
[ "$n" -gt 0 ] || { echo "hfget: the listing has no files" >&2; exit 3; }
need=$(awk -F'\t' '{s += $1} END {printf "%.1f", s / 1073741824}' "$list")
# Count what is still to fetch before creating $dest or touching any file on disk, so an
# out-of-space exit 3 leaves the filesystem unchanged.
todo=0
need_fetch=0
man_prev=$dest/.hfget-manifest.prev
man_in=$dest/.hfget-manifest
[ -f "$man_in" ] || [ ! -f "$man_prev" ] || man_in=$man_prev
# Split by expansion, as the child does: a tab is IFS whitespace, so `read` would merge a non-LFS
# file's empty key into the next field.
while IFS= read -r line; do
    size=${line%%	*}; rest=${line#*	}; oid=${rest%%	*}; path=${rest#*	}
    if [ -L "$dest/$path" ] || [ ! -f "$dest/$path" ]; then
        need_fetch=1
        todo=$((todo + size))
        continue
    fi
    cur=$(stat -c %s "$dest/$path")
    if [ "$cur" = "$size" ]; then
        if [ -f "$man_in" ]; then
            rec=$(p="$path" awk -F'\t' '$2==ENVIRON["p"]{print $1; exit}' "$man_in")
            if [ -n "$rec" ] && [ "$rec" != "${oid:-$size}" ]; then
                need_fetch=1
                todo=$((todo + size))
            fi
        fi
    elif [ "$cur" -gt "$size" ] || [ -z "$oid" ]; then
        need_fetch=1
        todo=$((todo + size))
    else
        need_fetch=1
        todo=$((todo + size - cur))
    fi
done < "$list"
# Free space in KiB from POSIX `df -Pk` on the nearest existing ancestor of $dest; the container
# image's busybox df lacks GNU's `-BG --output=avail`.
probe=$dest
while [ ! -e "$probe" ]; do
    parent=$(dirname "$probe")
    [ "$parent" = "$probe" ] && break
    probe=$parent
done
free=$(df -Pk "$probe" | awk 'NR == 2 { print $4 }')
echo "hfget: $n file(s), $need GiB -> $dest"
[ "$have_st" -gt 0 ] && echo "hfget: safetensors present, pickle weight formats skipped"
echo "hfget: $(awk -v t="$todo" 'BEGIN { printf "%.1f", t / 1073741824 }') GiB to fetch," \
     "$(awk -v f="$free" 'BEGIN { printf "%.1f", f / 1048576 }') GiB free on the destination filesystem"
awk -v t="$todo" -v f="$free" 'BEGIN { exit !(t > f * 1024) }' \
    && { echo "hfget: THE DOWNLOAD DOES NOT FIT" >&2; exit 3; }

mkdir -p "$dest"
man_tmp=$dest/.hfget-manifest.tmp
: > "$man_tmp"
# When updating an existing directory, preserve the prior manifest at .hfget-manifest.prev while
# removing the live .hfget-manifest so an interrupted update neither claims the directory is a
# complete revision nor loses the prior OIDs needed to detect same-size changed files on resume.
if [ "$need_fetch" -eq 1 ] && [ -f "$dest/.hfget-manifest" ]; then
    mv "$dest/.hfget-manifest" "$man_prev"
    export HFGET_MAN_IN="$man_prev"
elif [ -f "$dest/.hfget-manifest" ]; then
    export HFGET_MAN_IN="$dest/.hfget-manifest"
elif [ -f "$man_prev" ]; then
    export HFGET_MAN_IN="$man_prev"
else
    export HFGET_MAN_IN="$dest/.hfget-manifest"
fi

export HFGET_CHILD=1 HFGET_DEST="$dest" HFGET_REPO="$repo" HFGET_REV="$rev" HFGET_MAN_OUT="$man_tmp"
self=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
tr '\n' '\0' < "$list" | xargs -0 -P "$jobs" -I{} sh "$self" "{}" \
    || { echo "hfget: incomplete -- re-run to resume" >&2; exit 1; }
mv "$man_tmp" "$dest/.hfget-manifest"
rm -f "$man_prev"
man_tmp=""
echo "hfget: complete -- $(du -sh "$dest" | cut -f1) in $dest"
