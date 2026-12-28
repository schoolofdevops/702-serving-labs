#!/usr/bin/env bash
# Exercise the real-GPU code path (pins, docker start/stop, container tracking, snapshot mode) without a GPU:
# copies labs/ to a scratch folder, fills fake pins THERE, puts a fake docker first on PATH. Usage:
#   test/selftest.sh <scratch dir> [module ...]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCR="${1:?scratch dir}"; shift || true
mkdir -p "$SCR"
rsync -a --delete --exclude out --exclude __pycache__ --exclude node_modules "$HERE/../../../" "$SCR/labs/"
cat > "$SCR/labs/pins.env" <<'PINS'
VLLM_IMAGE=fake/vllm:1
SGLANG_IMAGE=fake/sglang:1
VLLM_IMAGE_DIGEST=sha256:00
SGLANG_IMAGE_DIGEST=sha256:00
SMALL_MODEL=fake/model
SMALL_MODEL_REVISION=abc
REASONING_PARSER=fake
TOOL_CALL_PARSER_VLLM=fake
TOOL_CALL_PARSER_SGLANG=fake
REASONING_PARSER_SGLANG=fake
ADAPTER_PATH=/tmp
PINS
cd "$SCR/labs"
env -i HOME="$HOME" PATH="$HERE/fake-bin:$PATH" TERM=dumb LANG=C.UTF-8 \
  FAKE_DOCKER_STATE="$SCR/fake-state" FAKE_DOCKER_LABS="$SCR/labs" GPU_RUN_TIMEOUT=60 GPU_RUN_HEALTH_TIMEOUT=60 \
  GPU_RUN_PASS_ENV="FAKE_DOCKER_STATE FAKE_DOCKER_LABS" GPU_RUN_SNAPSHOT=1 tools/gpu-run/run.sh "$@"
echo "containers left in the fake registry (expect none):"; ls "$SCR/fake-state" 2>/dev/null | /usr/bin/grep -v log || true
