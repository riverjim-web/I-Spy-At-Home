#!/bin/bash
# Job 025: I-Spy timing dial and depth control (PREREG4), job 2 of 2: confirm on fresh material, once, and report.
trap '' HUP; exec < /dev/null
set -u
LAB="$HOME/agent/lab"; cd "$LAB/ispy"
export HF_HOME="$LAB/.cache/huggingface" HF_HUB_OFFLINE=1 LAB
PY="$LAB/.venv/bin/python"
"$PY" pilot4.py confirm || exit 20
"$PY" pilot4.py report
echo "== $(date '+%F %T') job 025 done =="
