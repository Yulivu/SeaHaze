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
PARTS=16

mkdir -p "$DEST"

fetch_small() {
  local name=$1
  curl -fsS "http://127.0.0.1:${START_PORT}/${name}" -o "$DEST/${name}.tmp"
  mv "$DEST/${name}.tmp" "$DEST/${name}"
}

fetch_ranged() {
  local name=$1
  local size
  size=$(curl -fsSI "http://127.0.0.1:${START_PORT}/${name}" | awk 'BEGIN{IGNORECASE=1} /Content-Length:/ {print $2}' | tr -d '\r')
  [[ -n "$size" ]]
  local base=$(((size + PARTS - 1) / PARTS))
  local work="$DEST/.${name}.parts"
  rm -rf "$work"
  mkdir -p "$work"
  local pids=()
  for ((i = 0; i < PARTS; i++)); do
    local start=$((i * base))
    ((start >= size)) && break
    local end=$((start + base - 1))
    ((end >= size)) && end=$((size - 1))
    local port=$((START_PORT + i))
    local part
    part=$(printf "part%02d" "$i")
    LD_LIBRARY_PATH="$ARIA_LIB" "$ARIA" \
      --file-allocation=none \
      --allow-overwrite=true \
      --auto-file-renaming=false \
      --max-connection-per-server=1 \
      --split=1 \
      --header="Range: bytes=${start}-${end}" \
      --dir="$work" \
      --out="$part" \
      "http://127.0.0.1:${port}/${name}" \
      > "$work/${part}.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid"
  done
  find "$work" -maxdepth 1 -type f -name "part[0-9][0-9]" | sort | xargs cat > "$DEST/${name}.tmp"
  local actual
  actual=$(stat -c %s "$DEST/${name}.tmp")
  [[ "$actual" -eq "$size" ]]
  mv "$DEST/${name}.tmp" "$DEST/${name}"
}

fetch_ranged project-data.tar.xz
fetch_ranged code-tree.tar.xz
fetch_ranged code.bundle
for name in ACCOUNTING.json HANDOFF.md SHA256SUMS code-files.list code_files.sha256 project-files.list project_files.sha256; do
  fetch_small "$name"
done

cd "$DEST"
sha256sum -c SHA256SUMS
tar -tf project-data.tar.xz >/dev/null
tar -tf code-tree.tar.xz >/dev/null
git bundle verify code.bundle
echo "ARIA_PULL_OK"
