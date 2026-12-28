#!/usr/bin/env bash
# Start the module 2 endpoint: private (loopback only), bounded, and answering with thinking text.
#   start-endpoint.sh vllm   real engine from the pinned image, needs an NVIDIA GPU
#   start-endpoint.sh mock   the supplied mock streaming server, no GPU, no timing value
# Both answer on http://127.0.0.1:8000 under the model name "small". Stop with Ctrl-C.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/../common.sh"

MAX_MODEL_LEN=4096        # prompt plus output, in tokens
MAX_OUTPUT_TOKENS=128     # the most tokens one reply may use; a request that asks for more is cut at this number
PORT=8000
# Mock only: EVENT_DELAY_MS=300 makes the stream slow enough to watch a running request by hand.
EVENT_DELAY_MS="${EVENT_DELAY_MS:-20}"

case "${1:-}" in
  vllm)
    load_pins VLLM_IMAGE SMALL_MODEL SMALL_MODEL_REVISION REASONING_PARSER
    # --reasoning-parser splits thinking text from the answer, so the delta carries a reasoning field.
    exec docker run --rm --gpus all --ipc=host \
      -p 127.0.0.1:${PORT}:8000 \
      -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
      "$VLLM_IMAGE" \
      --model "$SMALL_MODEL" --revision "$SMALL_MODEL_REVISION" \
      --served-model-name small \
      --host 0.0.0.0 --port 8000 \
      --max-model-len "$MAX_MODEL_LEN" \
      --reasoning-parser "$REASONING_PARSER" \
      --override-generation-config "{\"max_new_tokens\": ${MAX_OUTPUT_TOKENS}}"
    ;;
  mock)
    # Thinking text first in a "reasoning" field (vLLM's name), and three tokens in the first event
    # of each field, so the first-event token count has something to show.
    exec uv run --project "$HERE/.." python "$HERE/../tools/mock_server/mock_server.py" \
      --host 127.0.0.1 --port "$PORT" --served-model-name small \
      --max-model-len "$MAX_MODEL_LEN" --max-output-tokens "$MAX_OUTPUT_TOKENS" \
      --reasoning reasoning --first-event-tokens 3 --event-delay-ms "$EVENT_DELAY_MS"
    ;;
  *)
    echo "usage: $0 vllm|mock" >&2
    exit 2
    ;;
esac
