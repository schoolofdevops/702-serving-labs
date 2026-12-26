#!/usr/bin/env bash
# Start one engine for the comparison: private (loopback only), one at a time, flags from m8/flags/.
#   start-engine.sh vllm|sglang   the real engine from its pinned image, needs an NVIDIA GPU
#   start-engine.sh mock-a|mock-b  a toy stand-in engine on the laptop, no GPU, no timing value
# Extra arguments go to the engine after the flags file. Answers on http://127.0.0.1:8000 under the
# model name "small" (set SERVING_LAB_PORT to use another port). Stop with Ctrl-C.
# Both real engines run with the dev routes on, so the cache can be cleared between runs.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/../common.sh"

ENGINE="${1:-}"
[ $# -gt 0 ] && shift
PORT="${SERVING_LAB_PORT:-8000}"
FLAGS_FILE="$HERE/flags/${ENGINE}.flags"
if [ ! -f "$FLAGS_FILE" ]; then
  echo "usage: $0 vllm|sglang|mock-a|mock-b [extra engine arguments]" >&2
  exit 2
fi
FLAGS="$(sed -e '/^[[:space:]]*#/d' -e '/^[[:space:]]*$/d' "$FLAGS_FILE" | tr '\n' ' ')"
case "$FLAGS" in
  *TBD*)
    if [ "$ENGINE" = vllm ] || [ "$ENGINE" = sglang ]; then
      echo "$FLAGS_FILE still holds a TBD-after-S0 value (the memory fraction is measured on the reference GPU)." >&2
      echo "Stop: use the mock route (mock-a, mock-b), or wait for the pin." >&2
      exit 1
    fi
    ;;
esac

case "$ENGINE" in
  vllm)
    load_pins VLLM_IMAGE VLLM_IMAGE_DIGEST SMALL_MODEL SMALL_MODEL_REVISION
    # shellcheck disable=SC2086
    exec docker run --rm --gpus all --ipc=host \
      -p 127.0.0.1:${PORT}:8000 -e VLLM_SERVER_DEV_MODE=1 \
      -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
      "${VLLM_IMAGE}@${VLLM_IMAGE_DIGEST}" \
      --model "$SMALL_MODEL" --revision "$SMALL_MODEL_REVISION" \
      --host 0.0.0.0 --port 8000 $FLAGS "$@"
    ;;
  sglang)
    load_pins SGLANG_IMAGE SGLANG_IMAGE_DIGEST SMALL_MODEL SMALL_MODEL_REVISION
    # shellcheck disable=SC2086
    exec docker run --rm --gpus all --ipc=host \
      -p 127.0.0.1:${PORT}:8000 \
      -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
      "${SGLANG_IMAGE}@${SGLANG_IMAGE_DIGEST}" \
      python3 -m sglang.launch_server --model-path "$SMALL_MODEL" --revision "$SMALL_MODEL_REVISION" \
      --host 0.0.0.0 --port 8000 $FLAGS "$@"
    ;;
  mock-a)
    # The first stand-in clears its cache only in dev mode, like vLLM.
    export VLLM_SERVER_DEV_MODE="${VLLM_SERVER_DEV_MODE:-}"
    # shellcheck disable=SC2086
    exec uv run --project "$HERE/.." python "$HERE/toy_engine.py" mock-a --port "$PORT" $FLAGS "$@"
    ;;
  mock-b)
    # shellcheck disable=SC2086
    exec uv run --project "$HERE/.." python "$HERE/toy_engine.py" mock-b --port "$PORT" $FLAGS "$@"
    ;;
  *)
    echo "usage: $0 vllm|sglang|mock-a|mock-b [extra engine arguments]" >&2
    exit 2
    ;;
esac
