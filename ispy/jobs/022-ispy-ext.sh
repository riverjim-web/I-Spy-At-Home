#!/bin/bash
# Job 022: I-Spy extension (PREREG2). Llama only: vectors at early layers, dev sweep of 20 settings,
# choose one by the fixed rule, confirm once on fresh sentences and words, report.
trap '' HUP; exec < /dev/null
set -u
LAB="$HOME/agent/lab"; cd "$LAB/ispy"
export HF_HOME="$LAB/.cache/huggingface" HF_HUB_OFFLINE=1 LAB
PY="$LAB/.venv/bin/python"
"$PY" pilot2.py vectors,sweep || exit 20
"$PY" pilot2.py select || exit 21
"$PY" pilot2.py confirm || exit 22
"$PY" pilot2.py report
echo "== $(date '+%F %T') job 022 done =="
