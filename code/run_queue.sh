#!/bin/bash
# Run a sequence of experiment commands one at a time (start this with low CPU priority).
# usage: bash code/run_queue.sh "code/run_exp.py intra tid2013 10" "code/abl_feat.py tid2013 10" ...
cd "$(dirname "$0")/.."   # repository root
set -o pipefail   # report the exit code of python, not of grep
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 N_JOBS=${N_JOBS:-6}; export OMP_NUM_THREADS=$N_JOBS MKL_NUM_THREADS=$N_JOBS
for c in "$@"; do
  echo "=== START $c  $(date +%H:%M:%S)"
  eval "python $c" 2>&1 | { grep --line-buffered -v -i "warn" || true; } && s=ok || s=FAILED
  echo "=== END $c  $s  $(date +%H:%M:%S)"
done
echo "QUEUE FINISHED"
