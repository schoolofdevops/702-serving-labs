#!/usr/bin/env bash
# Start the pinned vLLM engine with request logging on and the log level at DEBUG.
# Needs an NVIDIA GPU and the pinned model. The container is named m3-vllm so you can read
# its process list and its log by name. Loopback only. Stop with Ctrl-C.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/../common.sh"
load_pins VLLM_IMAGE SMALL_MODEL SMALL_MODEL_REVISION

PORT="${PORT:-8000}"
exec docker run --rm --name m3-vllm --gpus all --ipc=host \
  -p 127.0.0.1:${PORT}:8000 \
  -e VLLM_LOGGING_LEVEL=DEBUG \
  -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
  "$VLLM_IMAGE" \
  --model "$SMALL_MODEL" --revision "$SMALL_MODEL_REVISION" \
  --served-model-name small \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 4096 \
  --enable-log-requests --enable-log-outputs
