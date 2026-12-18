#!/bin/bash
# Job 021: I-Spy pilot, step 2 (unattended chain). Gate 1 on TEST once per model, then for up to two
# passers: vectors, dev sweep, operating point by the pre-registered rule, gate 2 on TEST once, free text.
# Last: grade the free text with gemma4:26b in Ollama, and build results/report.json.
trap '' HUP; exec < /dev/null
set -u
LAB="$HOME/agent/lab"; cd "$LAB"
export HF_HOME="$LAB/.cache/huggingface" HF_HUB_OFFLINE=1 LAB
PY="$LAB/.venv/bin/python"; P="$LAB/ispy/pilot.py"
for m in llama qwen gptoss; do
  [ -f "$LAB/ispy/results/$m/gate1_test.json" ] && { echo "gate1 test already run for $m; not rerunning"; continue; }
  "$PY" "$P" gate1 --model $m --split test || echo "FAILED gate1 $m"
done
PASS=$("$PY" "$P" decide1)
echo "gate 2 candidates: [$PASS]"
for m in $PASS; do
  "$PY" "$P" vectors,sweep --model $m || { echo "FAILED sweep $m"; continue; }
  "$PY" "$P" select --model $m
  [ -f "$LAB/ispy/results/$m/g2_test.jsonl" ] && { echo "g2 test already run for $m"; continue; }
  "$PY" "$P" g2test --model $m || echo "FAILED g2test $m"
done
ANY=""
for m in llama qwen gptoss; do
  if grep -q '"pass": true' "$LAB/ispy/results/$m/gate1_test.json" 2>/dev/null; then
    ANY=1; [ -f "$LAB/ispy/results/$m/free.jsonl" ] || "$PY" "$P" free --model $m || echo "FAILED free $m"
  fi
done
[ -n "$ANY" ] && "$PY" "$LAB/ispy/grade.py"
"$PY" "$P" report
echo "== $(date '+%F %T') job 021 done =="
