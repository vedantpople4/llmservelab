#!/bin/bash
# Run experiments/paper_01.yaml, then experiments/paper_01_trace.yaml, on the Mac until every
# point is done. One vLLM server serves both suites. Before each point the runner waits for AC
# power and for LM Studio, Hermes and Unsloth to quit, rather than exiting, so a long run
# survives unplugging. A point that ran partly on battery stays pending and runs again.
#
#   caffeinate -is scripts/run_paper01.sh > results/_logs/paper01-$(date -u +%Y%m%dT%H%M%SZ).log 2>&1
set -u
trap 'echo "=== exit $? $(date -u +%H:%M:%SZ)"' EXIT
cd "$(dirname "$0")/.." || exit 2

SUITES=(experiments/paper_01.yaml experiments/paper_01_trace.yaml)
COOLDOWN_S=600
MAX_TRIES=2
VLLM=${VLLM:-$HOME/.venv-vllm-metal/bin/vllm}
SERVER_LOG_DIR=results/_logs
GPU_APPS='^/Applications/LM Studio.app/Contents/MacOS/|LM Studio Helper \(GPU\)|(^| )[^ :=]*/\.(lmstudio|hermes|unsloth)/|(^| )[^ :=]*llama-server'
SERVE=(Qwen/Qwen2.5-7B-Instruct-AWQ --revision b25037543e9394b818fdfca67ab2a00ecc7dd641
  --host 127.0.0.1 --port 8000 --max-model-len 10240 --dtype float16 --no-enable-prefix-caching
  --max-num-seqs 256 --long-prefill-token-threshold 256 --gpu-memory-utilization 0.5)

now() { date -u +%H:%M:%SZ; }
fit() { ! pgrep -f "$GPU_APPS" >/dev/null && pmset -g batt | grep -q "'AC Power'"; }
wait_fit() {
  fit && return
  echo "waiting for AC power and for LM Studio, Hermes and Unsloth to quit $(now)"
  until fit; do sleep 30; done
  echo "fit to measure $(now)"
}
up() { curl -sf localhost:8000/v1/models >/dev/null; }

serve() {
  pkill -f 'vllm serve'; sleep 10
  local log=$SERVER_LOG_DIR/vllm-paper01-$(date -u +%Y%m%dT%H%M%SZ).log
  nohup "$VLLM" serve "${SERVE[@]}" >"$log" 2>&1 &
  for _ in $(seq 120); do up && break; sleep 5; done
  up || { echo "server failed to start ($log)"; exit 4; }
  grep -q "'long_prefill_token_threshold': 256" "$log" || { echo "flag mismatch: threshold"; exit 4; }
  grep -q "'scheduling_policy'" "$log" && { echo "flag mismatch: scheduling policy set"; exit 4; }
  echo "server up $(now) $(grep -o 'KV cache size: [0-9,]* tokens' "$log") log $log"
}

# macOS bash 3.2 has no associative arrays, so tries are one "suite:label" word per attempt.
TRIED=""
tried() { echo "$TRIED" | tr ' ' '\n' | grep -cxF "$1"; }

# Prints "<suite> <label>" for the first pending point, or nothing when all are done.
next_point() {
  local suite label
  for suite in "${SUITES[@]}"; do
    for label in $(uv run llmserve suite "$suite" --plan --out results | awk '$4 == "pending" {print $1}'); do
      [ "$(tried "$suite:$label")" -lt "$MAX_TRIES" ] && { echo "$suite $label"; return; }
    done
  done
}

wait_fit
serve
while read -r suite label < <(next_point) && [ -n "$label" ]; do
  echo "cool-down ${COOLDOWN_S} s before $label $(now)"
  sleep "$COOLDOWN_S"
  wait_fit
  up || { echo "server down before $label $(now)"; serve; }
  TRIED="$TRIED $suite:$label"
  uv run llmserve suite "$suite" --out results --only "$label"
done
pending=$(for s in "${SUITES[@]}"; do uv run llmserve suite "$s" --plan --out results | awk '$4 == "pending"'; done)
[ -z "$pending" ] && echo "all points done $(now)" || { echo "still pending after $MAX_TRIES tries:"; echo "$pending"; }
pkill -f 'vllm serve'
