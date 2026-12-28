#!/usr/bin/env bash
# Start one pinned engine for module 7 on http://127.0.0.1:8000 under the model name "small". Needs an NVIDIA GPU.
# Run one engine at a time: stop the first with Ctrl-C before you start the second.
#   start-engines.sh vllm   [--adapter] [--backend NAME]
#   start-engines.sh sglang [--adapter] [--backend NAME]
# --adapter  load the adapter from ADAPTER_PATH under the name ticket-adapter
# --backend  choose the grammar backend for constrained output (the name comes from each engine's own list)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$HERE/../common.sh"

usage() { echo "usage: $0 vllm|sglang [--adapter] [--backend NAME]" >&2; exit 2; }

ENGINE="${1:-}"
[ "$ENGINE" = vllm ] || [ "$ENGINE" = sglang ] || usage
shift
ADAPTER=0
BACKEND=""
while [ $# -gt 0 ]; do
  case "$1" in
    --adapter) ADAPTER=1; shift ;;
    --backend) [ $# -ge 2 ] || usage; BACKEND="$2"; shift 2 ;;
    *) usage ;;
  esac
done

MAX_MODEL_LEN=4096
HF="${HF_HOME:-$HOME/.cache/huggingface}"
PINS=(SMALL_MODEL SMALL_MODEL_REVISION)
[ "$ADAPTER" -eq 1 ] && PINS+=(ADAPTER_PATH)
# docker -v needs a full path: a pin that does not start with / is a path inside the labs folder
adapter_dir() { case "$ADAPTER_PATH" in /*) echo "$ADAPTER_PATH" ;; *) echo "$HERE/../$ADAPTER_PATH" ;; esac; }

case "$ENGINE" in
  vllm)
    load_pins VLLM_IMAGE "${PINS[@]}" REASONING_PARSER TOOL_CALL_PARSER_VLLM
    args=(--model "$SMALL_MODEL" --revision "$SMALL_MODEL_REVISION" --served-model-name small
          --host 0.0.0.0 --port 8000 --max-model-len "$MAX_MODEL_LEN"
          --enable-auto-tool-choice --tool-call-parser "$TOOL_CALL_PARSER_VLLM"
          --reasoning-parser "$REASONING_PARSER")
    mounts=(-v "$HF:/root/.cache/huggingface")
    if [ "$ADAPTER" -eq 1 ]; then
      mounts+=(-v "$(cd "$(adapter_dir)" && pwd):/adapter:ro")
      args+=(--enable-lora --lora-modules ticket-adapter=/adapter)
    fi
    [ -n "$BACKEND" ] && args+=(--structured-outputs-config.backend "$BACKEND")
    exec docker run --rm --gpus all --ipc=host -p 127.0.0.1:8000:8000 "${mounts[@]}" "$VLLM_IMAGE" "${args[@]}"
    ;;
  sglang)
    load_pins SGLANG_IMAGE "${PINS[@]}" REASONING_PARSER_SGLANG TOOL_CALL_PARSER_SGLANG
    args=(python3 -m sglang.launch_server --model-path "$SMALL_MODEL" --revision "$SMALL_MODEL_REVISION"
          --served-model-name small --host 0.0.0.0 --port 8000 --context-length "$MAX_MODEL_LEN"
          --tool-call-parser "$TOOL_CALL_PARSER_SGLANG" --reasoning-parser "$REASONING_PARSER_SGLANG")
    mounts=(-v "$HF:/root/.cache/huggingface")
    if [ "$ADAPTER" -eq 1 ]; then
      mounts+=(-v "$(cd "$(adapter_dir)" && pwd):/adapter:ro")
      args+=(--enable-lora --lora-paths ticket-adapter=/adapter)
    fi
    [ -n "$BACKEND" ] && args+=(--grammar-backend "$BACKEND")
    exec docker run --rm --gpus all --ipc=host -p 127.0.0.1:8000:8000 "${mounts[@]}" "$SGLANG_IMAGE" "${args[@]}"
    ;;
esac
