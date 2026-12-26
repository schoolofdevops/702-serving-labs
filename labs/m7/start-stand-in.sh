#!/usr/bin/env bash
# Start the module 7 laptop endpoint: one server that plays two engines, /vllm and /sglang.
# The replies are scripted, not recorded from a real engine. Stop with Ctrl-C.
#   start-stand-in.sh                      the SGLang side sends one wrong tool argument, on purpose
#   start-stand-in.sh --no-planted-fault   switch that off
# PORT=8001 start-stand-in.sh              listen on another port (default 8000)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec uv run --project "$HERE/.." python "$HERE/engine_stand_in.py" --host 127.0.0.1 --port "${PORT:-8000}" "$@"
