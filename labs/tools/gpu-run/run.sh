#!/usr/bin/env bash
# Run the GPU-route blocks of the lab pages unattended. See README.md.
#   ./run.sh [m2 m3 ...]   ./run.sh --check   ./run.sh --sync   ./run.sh prefetch
#   GPU_RUN_DRY=mock ./run.sh m4    laptop rehearsal against the mock/toy routes
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."          # the labs/ folder: every command on the pages is written for it
command -v python3 >/dev/null || { echo "python3 is required" >&2; exit 2; }
exec python3 -I "$HERE/run.py" "$@"
