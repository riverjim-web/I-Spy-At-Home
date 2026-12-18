#!/bin/bash
# Job 029: I-Spy rival-cause dial (PREREG6), job 2 of 2: confirm on fresh material, once, and report.
trap '' HUP; exec < /dev/null
set -u
LAB="$HOME/agent/lab"; cd "$LAB/ispy"
export HF_HOME="$LAB/.cache/huggingface" HF_HUB_OFFLINE=1 LAB
PY="$LAB/.venv/bin/python"
"$PY" pilot6.py confirm || exit 20
"$PY" pilot6.py report
echo "== $(date '+%F %T') job 029 done =="
