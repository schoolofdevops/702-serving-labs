#!/usr/bin/env bash
# S0: GPU feasibility session for course 702 (instructor tool, not a learner lab).
#
# Run on the reference GPU host (AWS g5.xlarge, one A10G 24 GB) with the NVIDIA driver, docker and the
# NVIDIA Container Toolkit installed. It answers, with files, the questions the design left open:
#   1. Do both engine images start on this host and driver?
#   2. Do both model pairs load on each engine, and how much GPU memory is left?
#   3. What do the tool-call and reasoning parsers return on each engine?
#   4. What are the metric names on the live endpoint?
#   5. Does AIPerf export per-request records?
#   6. Are 4 vCPUs, 16 GiB and the disk enough?
#
# Nothing here is a benchmark. No latency number from this script is published.
# A failed step is recorded and the script goes on to the next one.
#
# Flags marked UNVERIFIED were read in the engines' documentation on 2026-12-24 and have not been run.
# This script is the first run. Read summary.md and the per-step logs before trusting any of them.
#
# Usage:   bash s0.sh [output-dir]
# Options (environment):
#   S0_MAX_MINUTES   automatic host shutdown after this many minutes (default 240; 0 = no timer)
#   S0_ONLY          space-separated list of steps to run: host images vllm sglang aiperf (default: all)
#   HF_HOME          model cache on the host (default: $HOME/hf-cache), mounted into every container

set -u

OUT="${1:-s0-report-$(date -u +%Y%m%dT%H%M%SZ)}"
S0_MAX_MINUTES="${S0_MAX_MINUTES:-240}"
S0_ONLY="${S0_ONLY:-host images vllm sglang aiperf}"
HF_HOME="${HF_HOME:-$HOME/hf-cache}"

VLLM_IMAGE="vllm/vllm-openai:v0.35.0"
SGLANG_IMAGE="lmsysorg/sglang:v1.0.1"
AIPERF_VERSION="0.15.0"

# name|revision|family   (family decides the parsers and whether thinking is expected)
MODELS=(
  "Qwen/Qwen3-0.6B|c1899de289a04d12100db370d81485cdf75e47ca|qwen3"
  "Qwen/Qwen3-8B|b968826d9c46dd6066d109eabc6255188de91218|qwen3"
  "Qwen/Qwen2.5-0.5B-Instruct|7ae557604adf67be50417f59c2c2f167def9a775|qwen25"
  "Qwen/Qwen2.5-7B-Instruct|a09a35458c702b33eeacc393d103063234e8bc28|qwen25"
)

PORT=8000
START_TIMEOUT_S=1500
CONTAINER="s0-engine"

mkdir -p "$OUT" "$HF_HOME"
SUMMARY="$OUT/summary.md"
: > "$SUMMARY"

note() { printf '%s\n' "$*" | tee -a "$SUMMARY"; }
want() { case " $S0_ONLY " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
slug() { printf '%s' "$1" | tr '/:' '__'; }

record() { # record <label> <command...> : run, keep output, never stop the script
  local label="$1"; shift
  local log="$OUT/$label.log"
  if "$@" > "$log" 2>&1; then note "- OK   $label"; return 0
  else note "- FAIL $label (exit $?, see $label.log)"; return 1; fi
}

stop_engine() { docker rm -f "$CONTAINER" > /dev/null 2>&1 || true; }
trap stop_engine EXIT

wait_ready() { # wait_ready <label> : poll /health, write the seconds it took
  local label="$1" t0 now
  t0=$(date +%s)
  while :; do
    if curl -fsS -o /dev/null "http://127.0.0.1:$PORT/health"; then
      now=$(date +%s); echo "$((now - t0))" > "$OUT/$label.startup-seconds"
      note "- OK   $label ready after $((now - t0)) s"
      return 0
    fi
    if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
      note "- FAIL $label container exited before it was ready (see $label.container.log)"
      return 1
    fi
    now=$(date +%s)
    if [ $((now - t0)) -ge "$START_TIMEOUT_S" ]; then
      note "- FAIL $label not ready after $START_TIMEOUT_S s"
      return 1
    fi
    sleep 5
  done
}

post() { # post <label> <json body> : save the raw response and the HTTP status
  local label="$1" body="$2"
  curl -sS -N -o "$OUT/$label.response" -w '%{http_code}\n' \
    -H 'Content-Type: application/json' -d "$body" \
    "http://127.0.0.1:$PORT/v1/chat/completions" > "$OUT/$label.status" 2> "$OUT/$label.curl-err"
  note "- HTTP $(cat "$OUT/$label.status" 2>/dev/null) $label"
}

probe_engine() { # probe_engine <label> <model> <family>
  local label="$1" model="$2" family="$3"

  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader > "$OUT/$label.gpu-memory" 2>&1
  note "- GPU memory after load, $label: $(cat "$OUT/$label.gpu-memory")"
  free -m > "$OUT/$label.host-memory" 2>&1
  curl -sS "http://127.0.0.1:$PORT/metrics" > "$OUT/$label.metrics" 2> /dev/null
  grep -oE '^(vllm|sglang):[a-zA-Z0-9_]+' "$OUT/$label.metrics" | sort -u > "$OUT/$label.metric-names"
  note "- $(wc -l < "$OUT/$label.metric-names" | tr -d ' ') metric names in $label.metric-names"
  curl -sS "http://127.0.0.1:$PORT/v1/models" > "$OUT/$label.models" 2> /dev/null

  post "$label.chat" "{\"model\":\"$model\",\"max_tokens\":64,\"temperature\":0,
    \"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word: ready\"}]}"

  post "$label.stream" "{\"model\":\"$model\",\"max_tokens\":64,\"temperature\":0,\"stream\":true,
    \"stream_options\":{\"include_usage\":true},
    \"messages\":[{\"role\":\"user\",\"content\":\"Count from one to five in words.\"}]}"

  # Thinking left on, with the small output limits of the example application (64 and 160 tokens).
  # The question: does the answer come back empty?
  for limit in 64 160; do
    post "$label.thinking-default-$limit" "{\"model\":\"$model\",\"max_tokens\":$limit,\"temperature\":0,
      \"messages\":[{\"role\":\"user\",\"content\":\"A parcel left on Monday and takes three days. Which day does it arrive? Answer in one word.\"}]}"
  done

  if [ "$family" = "qwen3" ]; then
    # Hard switch through the chat template (UNVERIFIED request field on both engines).
    post "$label.thinking-off-64" "{\"model\":\"$model\",\"max_tokens\":64,\"temperature\":0,
      \"chat_template_kwargs\":{\"enable_thinking\":false},
      \"messages\":[{\"role\":\"user\",\"content\":\"A parcel left on Monday and takes three days. Which day does it arrive? Answer in one word.\"}]}"
    # Soft switch in the prompt.
    post "$label.thinking-soft-64" "{\"model\":\"$model\",\"max_tokens\":64,\"temperature\":0,
      \"messages\":[{\"role\":\"user\",\"content\":\"A parcel left on Monday and takes three days. Which day does it arrive? Answer in one word. /no_think\"}]}"
  fi

  post "$label.tool-call" "{\"model\":\"$model\",\"max_tokens\":256,\"temperature\":0,\"tool_choice\":\"auto\",
    \"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_status\",\"description\":\"Look up the status of one item by its id\",
      \"parameters\":{\"type\":\"object\",\"properties\":{\"item_id\":{\"type\":\"string\"}},\"required\":[\"item_id\"]}}}],
    \"messages\":[{\"role\":\"user\",\"content\":\"What is the status of item AB-1042?\"}]}"

  post "$label.json-schema" "{\"model\":\"$model\",\"max_tokens\":128,\"temperature\":0,
    \"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"verdict\",\"schema\":{\"type\":\"object\",
      \"properties\":{\"late\":{\"type\":\"boolean\"},\"reason\":{\"type\":\"string\"}},\"required\":[\"late\",\"reason\"]}}},
    \"messages\":[{\"role\":\"user\",\"content\":\"An item promised for Tuesday arrived on Thursday. Is it late? Answer as JSON.\"}]}"

  # Which field carries the thinking text: reasoning or reasoning_content?
  grep -ohE '"reasoning(_content)?"' "$OUT/$label".*.response 2> /dev/null | sort | uniq -c > "$OUT/$label.reasoning-fields"
  note "- reasoning fields seen, $label: $(tr '\n' ' ' < "$OUT/$label.reasoning-fields")"

  # A second scrape, to see which counters moved and whether names end in _total.
  curl -sS "http://127.0.0.1:$PORT/metrics" > "$OUT/$label.metrics-after" 2> /dev/null
}

run_vllm() { # run_vllm <model> <revision> <family>
  local model="$1" rev="$2" family="$3" label parser_args=()
  label="vllm.$(slug "$model")"
  note ""; note "### vLLM, $model"
  stop_engine
  # UNVERIFIED: tool-call parser name for Qwen3 on vLLM. hermes is the documented one for Qwen2.5.
  [ "$family" = "qwen3" ] && parser_args=(--reasoning-parser qwen3)
  docker run -d --name "$CONTAINER" --gpus all --ipc=host \
    -p "127.0.0.1:$PORT:8000" -v "$HF_HOME:/root/.cache/huggingface" \
    "$VLLM_IMAGE" \
    --model "$model" --revision "$rev" --host 0.0.0.0 --port 8000 \
    --max-model-len 8192 --gpu-memory-utilization 0.90 \
    --enable-auto-tool-choice --tool-call-parser hermes "${parser_args[@]}" \
    > "$OUT/$label.container-id" 2>&1 || { note "- FAIL $label docker run (see $label.container-id)"; return 1; }
  if wait_ready "$label"; then probe_engine "$label" "$model" "$family"; fi
  docker logs "$CONTAINER" > "$OUT/$label.container.log" 2>&1
  stop_engine
}

run_sglang() { # run_sglang <model> <revision> <family>
  local model="$1" rev="$2" family="$3" label parser_args=()
  label="sglang.$(slug "$model")"
  note ""; note "### SGLang, $model"
  stop_engine
  [ "$family" = "qwen3" ] && parser_args=(--reasoning-parser qwen3)
  # UNVERIFIED: --revision and --context-length spellings; --tool-call-parser qwen for both families.
  docker run -d --name "$CONTAINER" --gpus all --ipc=host --shm-size 16g \
    -p "127.0.0.1:$PORT:30000" -v "$HF_HOME:/root/.cache/huggingface" \
    "$SGLANG_IMAGE" \
    python3 -m sglang.launch_server --model-path "$model" --revision "$rev" \
    --host 0.0.0.0 --port 30000 --context-length 8192 \
    --enable-metrics --enable-cache-report --tool-call-parser qwen "${parser_args[@]}" \
    > "$OUT/$label.container-id" 2>&1 || { note "- FAIL $label docker run (see $label.container-id)"; return 1; }
  if wait_ready "$label"; then probe_engine "$label" "$model" "$family"; fi
  docker logs "$CONTAINER" > "$OUT/$label.container.log" 2>&1
  stop_engine
}

run_aiperf() {
  # Needs one engine up. Uses vLLM with the smallest model.
  local model="Qwen/Qwen2.5-0.5B-Instruct" rev="7ae557604adf67be50417f59c2c2f167def9a775" label="aiperf"
  note ""; note "### AIPerf $AIPERF_VERSION per-request export"
  if ! command -v uv > /dev/null 2>&1; then note "- FAIL aiperf: uv is not installed on the host"; return 1; fi
  record "aiperf.help" uvx --from "aiperf==$AIPERF_VERSION" aiperf profile --help
  stop_engine
  docker run -d --name "$CONTAINER" --gpus all --ipc=host \
    -p "127.0.0.1:$PORT:8000" -v "$HF_HOME:/root/.cache/huggingface" \
    "$VLLM_IMAGE" --model "$model" --revision "$rev" --host 0.0.0.0 --port 8000 --max-model-len 4096 \
    > "$OUT/$label.container-id" 2>&1 || { note "- FAIL aiperf: engine did not start"; return 1; }
  if wait_ready "$label.engine"; then
    mkdir -p "$OUT/aiperf-artifacts"
    # UNVERIFIED flags: check them against aiperf.help.log if this step fails.
    ( cd "$OUT/aiperf-artifacts" && record_dir=.. && \
      uvx --from "aiperf==$AIPERF_VERSION" aiperf profile \
        --model "$model" --url "http://127.0.0.1:$PORT" --endpoint-type chat --streaming \
        --concurrency 4 --request-count 40 > "$record_dir/aiperf.run.log" 2>&1 )
    note "- aiperf run exit $? (see aiperf.run.log)"
    find "$OUT/aiperf-artifacts" -type f | sort > "$OUT/aiperf.files"
    note "- $(wc -l < "$OUT/aiperf.files" | tr -d ' ') files written by AIPerf, listed in aiperf.files"
    note "- Read by hand: is there one record per request, with a start time, a first-token time and an end time?"
    # While the load client runs beside the engine, are 4 vCPUs and 16 GiB enough?
    uptime > "$OUT/aiperf.host-load" 2>&1; free -m >> "$OUT/aiperf.host-load" 2>&1
  fi
  docker logs "$CONTAINER" > "$OUT/$label.container.log" 2>&1
  stop_engine
}

# ----------------------------------------------------------------------------------------------------

note "# S0 feasibility report"
note ""
note "Started $(date -u +%Y-%m-%dT%H:%M:%SZ). Nothing in this report is a benchmark."

if [ "$S0_MAX_MINUTES" != "0" ]; then
  if sudo -n shutdown -h "+$S0_MAX_MINUTES" > "$OUT/shutdown-timer.log" 2>&1; then
    note "Automatic shutdown in $S0_MAX_MINUTES minutes. Cancel with: sudo shutdown -c"
  else
    note "WARNING: could not set the shutdown timer (see shutdown-timer.log). Stop the instance by hand."
  fi
fi

if want host; then
  note ""; note "## Host"
  record "host.gpu" nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  record "host.nvidia-smi" nvidia-smi
  record "host.cpu" nproc
  record "host.memory" free -m
  record "host.disk-before" df -h / "$HF_HOME"
  record "host.docker" docker version
  record "host.docker-gpu" docker run --rm --gpus all "$VLLM_IMAGE" --version
  record "host.os" cat /etc/os-release
fi

if want images; then
  note ""; note "## Images"
  for image in "$VLLM_IMAGE" "$SGLANG_IMAGE"; do
    t0=$(date +%s)
    record "pull.$(slug "$image")" docker pull "$image"
    note "- pull took $(( $(date +%s) - t0 )) s"
    docker image inspect --format '{{index .RepoDigests 0}}  {{.Size}} bytes' "$image" \
      > "$OUT/digest.$(slug "$image")" 2>&1
    note "- digest: $(cat "$OUT/digest.$(slug "$image")")"
  done
fi

if want vllm; then
  note ""; note "## vLLM"
  for row in "${MODELS[@]}"; do IFS='|' read -r m r f <<< "$row"; run_vllm "$m" "$r" "$f"; done
fi

if want sglang; then
  note ""; note "## SGLang"
  for row in "${MODELS[@]}"; do IFS='|' read -r m r f <<< "$row"; run_sglang "$m" "$r" "$f"; done
fi

if want aiperf; then run_aiperf; fi

note ""; note "## Disk"
record "host.disk-after" df -h / "$HF_HOME"
record "host.cache-size" du -sh "$HF_HOME"
record "host.docker-disk" docker system df

note ""
note "Finished $(date -u +%Y-%m-%dT%H:%M:%SZ). Copy the folder $OUT off the host, then stop the instance."
