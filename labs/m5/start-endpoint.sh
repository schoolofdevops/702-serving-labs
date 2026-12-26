#!/usr/bin/env bash
# Start the module 5 endpoint on http://127.0.0.1:8000 under the model name "small". Stop with Ctrl-C.
#   start-endpoint.sh vllm   real engine from the pinned image, needs an NVIDIA GPU
#   start-endpoint.sh toy    the toy server, which runs YOUR block allocator: no GPU, no latency to read
# Settings you may change by name:
#   GPU_MEM_FRACTION (vllm, default 0.90)   MAX_MODEL_LEN (vllm, default 4096)   PORT (default 8000)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/../common.sh"

PORT="${PORT:-8000}"
GPU_MEM_FRACTION="${GPU_MEM_FRACTION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
BLOCK_SIZE="${BLOCK_SIZE:-4}"
NUM_BLOCKS="${NUM_BLOCKS:-256}"
TOKEN_DELAY_MS="${TOKEN_DELAY_MS:-50}"

case "${1:-}" in
  vllm)
    load_pins VLLM_IMAGE SMALL_MODEL SMALL_MODEL_REVISION
    # Prefix caching is on by default in the pinned version. The block size is not set here: read it from the log.
    exec docker run --rm --gpus all --ipc=host \
      -p 127.0.0.1:${PORT}:8000 \
      -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
      "$VLLM_IMAGE" \
      --model "$SMALL_MODEL" --revision "$SMALL_MODEL_REVISION" \
      --served-model-name small \
      --host 0.0.0.0 --port 8000 \
      --max-model-len "$MAX_MODEL_LEN" \
      --gpu-memory-utilization "$GPU_MEM_FRACTION"
    ;;
  toy)
    # The toy server loads m5/block_allocator.py, so finish the allocator first (or set M5_ALLOCATOR_FILE).
    exec uv run --project "$HERE/.." python "$HERE/toy_server.py" \
      --host 127.0.0.1 --port "$PORT" --served-model-name small \
      --block-size "$BLOCK_SIZE" --num-blocks "$NUM_BLOCKS" --token-delay-ms "$TOKEN_DELAY_MS"
    ;;
  *)
    echo "usage: $0 vllm|toy" >&2
    exit 2
    ;;
esac
