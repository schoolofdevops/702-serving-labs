#!/usr/bin/env bash
# Start the module 4 engine: private (loopback only), with a small KV pool so preemption shows.
#   start-engine.sh toy    the toy engine: the scheduler you completed behind a metrics page, no GPU
#   start-engine.sh vllm   the pinned vLLM engine from its image, needs an NVIDIA GPU
# Both answer on http://127.0.0.1:8000. Stop with Ctrl-C.
# Change a limit for one start without editing this file:  SEATS=6 ./m4/start-engine.sh toy
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/../common.sh"

PORT="${PORT:-8000}"
SEATS="${SEATS:-3}"                 # the most requests in one round (vLLM: --max-num-seqs)
# BUDGET is the most tokens in one round (vLLM: --max-num-batched-tokens).
# KV_BLOCKS is the size of the KV pool, in blocks (vLLM: --num-gpu-blocks-override).
ROUND_MS="${ROUND_MS:-300}"         # toy only: how long one round lasts

case "${1:-}" in
  toy)
    BUDGET="${BUDGET:-64}"
    KV_BLOCKS="${KV_BLOCKS:-12}"
    exec uv run --project "$HERE/.." python "$HERE/toy_engine.py" \
      --host 127.0.0.1 --port "$PORT" --seats "$SEATS" --budget "$BUDGET" \
      --kv-blocks "$KV_BLOCKS" --round-ms "$ROUND_MS"
    ;;
  vllm)
    # GPU route: KV_BLOCKS counts 16-token blocks. These two starting values are tuned
    # when the instructor's recorded run is added.
    BUDGET="${BUDGET:-512}"
    KV_BLOCKS="${KV_BLOCKS:-64}"
    load_pins VLLM_IMAGE SMALL_MODEL SMALL_MODEL_REVISION
    exec docker run --rm --gpus all --ipc=host \
      -p 127.0.0.1:${PORT}:8000 \
      -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
      "$VLLM_IMAGE" \
      --model "$SMALL_MODEL" --revision "$SMALL_MODEL_REVISION" \
      --served-model-name small --host 0.0.0.0 --port 8000 \
      --max-model-len "$((KV_BLOCKS * 16 - 64))" --block-size 16 \
      --max-num-seqs "$SEATS" --max-num-batched-tokens "$BUDGET" \
      --num-gpu-blocks-override "$KV_BLOCKS"
    ;;
  *)
    echo "usage: $0 toy|vllm" >&2
    exit 2
    ;;
esac
