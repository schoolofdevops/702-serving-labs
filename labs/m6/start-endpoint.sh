#!/usr/bin/env bash
# Start the module 6 endpoint: private (loopback only), with the reuse report and the metrics on.
#   start-endpoint.sh sglang   real engine from the pinned image, needs an NVIDIA GPU
#   start-endpoint.sh toy      the toy radix server (m6/toy_server.py), no GPU, no latency value
# Both answer on http://127.0.0.1:${PORT:-8000} under the model name "small". Stop with Ctrl-C.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/../common.sh"

MAX_MODEL_LEN=4096       # prompt plus output, in tokens
PORT="${PORT:-8000}"
# Toy only: how many tokens its cache can hold.
CAPACITY="${CAPACITY:-4096}"

case "${1:-}" in
  sglang)
    load_pins SGLANG_IMAGE SMALL_MODEL SMALL_MODEL_REVISION
    # --enable-cache-report puts the reused tokens in usage.prompt_tokens_details.cached_tokens.
    # --enable-metrics turns on /metrics (cache hit rate, token usage, queue length).
    # The radix cache and the overlap scheduler are on by default: this script does not touch them.
    exec docker run --rm --gpus all --ipc=host \
      -p 127.0.0.1:${PORT}:8000 \
      -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
      "$SGLANG_IMAGE" \
      python3 -m sglang.launch_server \
      --model-path "$SMALL_MODEL" --revision "$SMALL_MODEL_REVISION" \
      --served-model-name small \
      --host 0.0.0.0 --port 8000 \
      --context-length "$MAX_MODEL_LEN" \
      --enable-cache-report --enable-metrics
    ;;
  toy)
    exec uv run --project "$HERE/.." python "$HERE/toy_server.py" \
      --host 127.0.0.1 --port "$PORT" --served-model-name small --capacity "$CAPACITY"
    ;;
  *)
    echo "usage: $0 sglang|toy" >&2
    exit 2
    ;;
esac
