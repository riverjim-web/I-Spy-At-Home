#!/bin/bash
# Job 020: I-Spy pilot, step 1. Download the two 8B models, then plumbing tests and gate 1 on DEV for all three.
trap '' HUP; exec < /dev/null
set -u
LAB="$HOME/agent/lab"; cd "$LAB"
export HF_HOME="$LAB/.cache/huggingface" HF_HUB_OFFLINE=0 LAB
PY="$LAB/.venv/bin/python"
echo "ollama resident: $(curl -s --max-time 5 http://localhost:11434/api/ps | grep -o '"name":"[^"]*"' || echo none)"
for m in llama qwen gptoss; do
  echo "=== $m $(date '+%T')"
  "$PY" "$LAB/ispy/pilot.py" plumb,gate1 --model $m --split dev || echo "FAILED $m exit $?"
done
echo "== $(date '+%F %T') job 020 done =="
