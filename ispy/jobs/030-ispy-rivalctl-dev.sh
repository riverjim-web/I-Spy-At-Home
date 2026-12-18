#!/bin/bash
# Job 030: I-Spy control run for the rival-cause dial (PREREG7), job 1 of 2: vectors, plumbing, dev rehearsal.
trap '' HUP; exec < /dev/null
set -u
LAB="$HOME/agent/lab"; cd "$LAB/ispy"
export HF_HOME="$LAB/.cache/huggingface" HF_HUB_OFFLINE=1 LAB
PY="$LAB/.venv/bin/python"
"$PY" pilot7.py vectors,plumb,dev || exit 20
"$PY" pilot7.py devreport || exit 21
echo "== $(date '+%F %T') job 030 done =="
