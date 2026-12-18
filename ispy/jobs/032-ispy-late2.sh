#!/bin/bash
# Job 032: I-Spy late-layer control under "on purpose" on two more sets, and strength in natural units (PREREG8).
trap '' HUP; exec < /dev/null
set -u
LAB="$HOME/agent/lab"; cd "$LAB/ispy"
export HF_HOME="$LAB/.cache/huggingface" HF_HUB_OFFLINE=1 LAB
PY="$LAB/.venv/bin/python"
"$PY" pilot8.py run || exit 20
"$PY" pilot8.py report
echo "== $(date '+%F %T') job 032 done =="
