#!/bin/bash
# Job 027: I-Spy match dial, wording and clean re-test (PREREG5), job 2 of 2: confirm on fresh material, once, and report.
trap '' HUP; exec < /dev/null
set -u
LAB="$HOME/agent/lab"; cd "$LAB/ispy"
export HF_HOME="$LAB/.cache/huggingface" HF_HUB_OFFLINE=1 LAB
PY="$LAB/.venv/bin/python"
"$PY" pilot5.py confirm || exit 20
"$PY" pilot5.py report
echo "== $(date '+%F %T') job 027 done =="
