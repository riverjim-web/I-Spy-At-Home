#!/bin/bash
# Job 026b (rerun of 026 after the plumbing-tolerance fix, see addendum): I-Spy match dial, wording and clean re-test (PREREG5), job 1 of 2: vectors, plumbing, dev rehearsal.
trap '' HUP; exec < /dev/null
set -u
LAB="$HOME/agent/lab"; cd "$LAB/ispy"
export HF_HOME="$LAB/.cache/huggingface" HF_HUB_OFFLINE=1 LAB
PY="$LAB/.venv/bin/python"
"$PY" pilot5.py vectors,plumb,dev || exit 20
"$PY" pilot5.py devreport || exit 21
echo "== $(date '+%F %T') job 026b done =="
