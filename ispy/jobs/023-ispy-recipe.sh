#!/bin/bash
# Job 023: I-Spy vector recipe comparison (PREREG3). Llama only, one run on fresh sentences and words.
trap '' HUP; exec < /dev/null
set -u
LAB="$HOME/agent/lab"; cd "$LAB/ispy"
export HF_HOME="$LAB/.cache/huggingface" HF_HUB_OFFLINE=1 LAB
PY="$LAB/.venv/bin/python"
"$PY" pilot3.py vectors,run || exit 20
"$PY" pilot3.py report
echo "== $(date '+%F %T') job 023 done =="
