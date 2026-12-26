# Shared by the lab scripts. Source it; do not run it.
LABS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# load_pins VAR [VAR ...]: read pins.env, then stop if any named pin is missing or still TBD.
load_pins() {
  set -a
  # shellcheck disable=SC1091
  . "$LABS_DIR/pins.env"
  set +a
  local v bad=0
  for v in "$@"; do
    if [ -z "${!v:-}" ] || [[ "${!v}" == TBD* ]]; then
      echo "pins.env: $v is not pinned yet (value: '${!v:-}')." >&2
      bad=1
    fi
  done
  if [ "$bad" -ne 0 ]; then
    echo "Stop: the model pin is decided after the GPU feasibility session. Use the mock route, or wait for the pin." >&2
    return 1
  fi
}
