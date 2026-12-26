#!/usr/bin/env bash
# Fetch the vLLM source at the pinned tag into ../vllm-src (next to the labs folder), only the folders the lab reads.
# A sparse, shallow, blob-on-demand clone: a few megabytes instead of the whole repository.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/../common.sh"
load_pins VLLM_VERSION
DEST="$HERE/../../vllm-src"
if [ -d "$DEST/.git" ]; then
  echo "../vllm-src already exists at $(git -C "$DEST" describe --tags 2>/dev/null || echo unknown); remove it to fetch again."
  exit 0
fi
git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$VLLM_VERSION" --filter=blob:none --sparse \
  https://github.com/vllm-project/vllm.git "$DEST"
git -C "$DEST" sparse-checkout set vllm/v1 vllm/entrypoints vllm/config docs/design
printf "*\n" > "$DEST/.gitignore"
echo "vLLM $(git -C "$DEST" describe --tags) in ../vllm-src"
