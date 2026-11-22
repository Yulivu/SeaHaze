#!/usr/bin/env bash
set -euo pipefail

: "${PROJECT_DATA:?PROJECT_DATA must be set}"
PATCHKV_COMMIT=${PATCHKV_COMMIT:-fd9f49063b905aea22b2d6d3cc429795fd1bea5b}
ROOT="$PROJECT_DATA/artifacts/third_party/PatchKV"
TARGET="$ROOT/$PATCHKV_COMMIT"

if [[ -d "$TARGET/.git" ]]; then
  git -C "$TARGET" fetch --depth 1 origin "$PATCHKV_COMMIT"
else
  mkdir -p "$ROOT"
  git clone https://github.com/cusasak/PatchKV.git "$TARGET"
fi
git -C "$TARGET" checkout --detach "$PATCHKV_COMMIT"
test "$(git -C "$TARGET" rev-parse HEAD)" = "$PATCHKV_COMMIT"
printf '%s\n' "$TARGET"
