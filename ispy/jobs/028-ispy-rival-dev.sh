#!/bin/bash
# Job 028: I-Spy rival-cause dial (PREREG6), job 1 of 2: vectors, plumbing, dev rehearsal.
trap '' HUP; exec < /dev/null
set -u
LAB="$HOME/agent/lab"; cd "$LAB/ispy"
export HF_HOME="$LAB/.cache/huggingface" HF_HUB_OFFLINE=1 LAB
PY="$LAB/.venv/bin/python"
"$PY" pilot6.py vectors,plumb,dev || exit 20
"$PY" pilot6.py devreport || exit 21
echo "== $(date '+%F %T') job 028 done =="
