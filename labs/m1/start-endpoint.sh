#!/usr/bin/env bash
# Start the lab endpoint: private (loopback only) and bounded (model length and output tokens).
#   start-endpoint.sh vllm   real engine from the pinned image, needs an NVIDIA GPU
#   start-endpoint.sh mock   the supplied mock streaming server, no GPU, no timing value
# Both answer on http://127.0.0.1:8000 under the model name "small". Stop with Ctrl-C.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/../common.sh"

MAX_MODEL_LEN=4096        # prompt plus output, in tokens
MAX_OUTPUT_TOKENS=128     # the most tokens one reply may use; a request that asks for more is cut at this number
PORT=8000

case "${1:-}" in
  vllm)
    load_pins VLLM_IMAGE SMALL_MODEL SMALL_MODEL_REVISION
    # -p 127.0.0.1:... publishes the port on loopback only. --host 0.0.0.0 is inside the container.
    exec docker run --rm --gpus all --ipc=host \
      -p 127.0.0.1:${PORT}:8000 \
      -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
      "$VLLM_IMAGE" \
      --model "$SMALL_MODEL" --revision "$SMALL_MODEL_REVISION" \
      --served-model-name small \
      --host 0.0.0.0 --port 8000 \
      --max-model-len "$MAX_MODEL_LEN" \
      --override-generation-config "{\"max_new_tokens\": ${MAX_OUTPUT_TOKENS}}"
    ;;
  mock)
    exec uv run --project "$HERE/.." python "$HERE/../tools/mock_server/mock_server.py" \
      --host 127.0.0.1 --port "$PORT" --served-model-name small \
      --max-model-len "$MAX_MODEL_LEN" --max-output-tokens "$MAX_OUTPUT_TOKENS"
    ;;
  *)
    echo "usage: $0 vllm|mock" >&2
    exit 2
    ;;
esac
