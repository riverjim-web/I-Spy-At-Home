#!/bin/bash
# Job 024: I-Spy timing dial and depth control (PREREG4), job 1 of 2: vectors, plumbing, dev, control choice.
trap '' HUP; exec < /dev/null
set -u
LAB="$HOME/agent/lab"; cd "$LAB/ispy"
export HF_HOME="$LAB/.cache/huggingface" HF_HUB_OFFLINE=1 LAB
PY="$LAB/.venv/bin/python"
"$PY" pilot4.py vectors,plumb,dev || exit 20
"$PY" pilot4.py select || exit 21
echo "== $(date '+%F %T') job 024 done =="
