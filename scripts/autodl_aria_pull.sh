#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: $0 DESTINATION" >&2
  exit 2
fi

DEST=$1
ARIA=/root/autodl-tmp/tools/aria2/root/usr/bin/aria2c
ARIA_LIB=/root/autodl-tmp/tools/aria2/root/usr/lib/x86_64-linux-gnu
START_PORT=18100

mkdir -p "$DEST"

fetch_small() {
  local name=$1
  curl -fsS "http://127.0.0.1:${START_PORT}/${name}" -o "$DEST/${name}.tmp"
  mv "$DEST/${name}.tmp" "$DEST/${name}"
}

fetch_chunks() {
  local group=$1
  local prefix=$2
  local count=$3
  local output=$4
  local work="$DEST/.${group}.parts"
  rm -rf "$work"
  mkdir -p "$work"
  local pids=()
  for ((i = 0; i < count; i++)); do
    local port=$((START_PORT + i))
    local part
    part=$(printf "part%02d" "$i")
    LD_LIBRARY_PATH="$ARIA_LIB" "$ARIA" \
      --file-allocation=none \
      --allow-overwrite=true \
      --auto-file-renaming=false \
      --max-connection-per-server=1 \
      --split=1 \
      --dir="$work" \
      --out="$part" \
      "http://127.0.0.1:${port}/physical_chunks/${group}/$(printf "%s.part.%02d" "$prefix" "$i")" \
      > "$work/${part}.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
  find "$work" -maxdepth 1 -type f -name "part[0-9][0-9]" | sort | xargs cat > "$DEST/${output}.tmp"
  mv "$DEST/${output}.tmp" "$DEST/${output}"
}

fetch_chunks project project-data 14 project-data.tar.xz
fetch_chunks code code-tree 2 code-tree.tar.xz
fetch_chunks bundle code 2 code.bundle
for name in ACCOUNTING.json HANDOFF.md SHA256SUMS code-files.list code_files.sha256 project-files.list project_files.sha256; do
  fetch_small "$name"
done

cd "$DEST"
sha256sum -c SHA256SUMS
tar -tf project-data.tar.xz >/dev/null
tar -tf code-tree.tar.xz >/dev/null
git bundle verify code.bundle
echo "ARIA_PULL_OK"
