#!/bin/bash
# Training runs and predictions of the final test F5 (protocol: results/exp/design_freeze.md, 2027-01-01). Nothing is scored here.
# bash code/server/run_f5.sh <jobs at the same time>      Can be started again: complete parts are skipped, broken runs go on.
# bash code/server/run_f5.sh list | status
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$RCME_ROOT"
OUT=results/exp/poolfr CK=results/ckpt/poolfr LOG="$RCME_HOME/logs"
mkdir -p "$OUT" "$CK"

TQ="--bb=topiq --crop=224 --lr=1e-4 --lr_bb=1e-4 --wd=1e-5 --pools=4 --per=4 --anchor=0"
CX="--crop=256 --anchor=0"

jobs_list() {  # tag ::: databases to predict ::: options
  for s in 1 2 3; do
    echo "f5-tq-usual-s$s ::: csiq,kadid10k ::: --data=tid2013:rel $TQ --epochs=60 --loss=usual --seed=$s"
    echo "f5-tq-within-s$s ::: csiq,kadid10k ::: --data=tid2013:rel $TQ --epochs=60 --loss=within --seed=$s"
    echo "f5-cx-usual-s$s ::: csiq,kadid10k ::: --data=tid2013:rel $CX --epochs=15 --pools=8 --per=1 --loss=usual --seed=$s"
    echo "f5-cx-within-s$s ::: csiq,kadid10k ::: --data=tid2013:rel $CX --epochs=15 --pools=2 --per=4 --loss=within --seed=$s"
  done
}

note() { echo "$(date '+%F %T') $*" >> "$LOG/run_f5.log"; }

one() {  # one run: train (or go on), then predict
  local tag="${1%% ::: *}" rest="${1#* ::: }"
  local dbs="${rest%% ::: *}" opt="${rest#* ::: }" n
  [ -e "$LOG/$tag.done" ] && return 0
  for n in 1 2 3; do
    note "$tag attempt $n"
    if [ ! -e "$OUT/$tag.json" ]; then
      [ -e "$CK/$tag.pt" ] && mv "$CK/$tag.pt" "$CK/$tag.pt.broken"  # weights without settings: broken off while it was saved
      "$PY" code/poolfr.py train $opt --tag="$tag" >> "$LOG/$tag.log" 2>&1 || { sleep 20; continue; }
    fi
    "$PY" code/poolfr.py predict "$tag" "$dbs" >> "$LOG/$tag.log" 2>&1 || { sleep 20; continue; }
    touch "$LOG/$tag.done"
    note "$tag complete"
    return 0
  done
  note "$tag FAILED after 3 attempts"
  return 1
}

case "${1:-}" in
  list) jobs_list ;;
  status)
    jobs_list | while read -r l; do t="${l%% ::: *}"
      if [ -e "$LOG/$t.done" ]; then echo "$t complete"; elif [ -e "$LOG/$t.log" ]; then echo "$t $(tail -n 1 "$LOG/$t.log" | cut -c1-120)"; else echo "$t waiting"; fi
    done
    tail -n 5 "$LOG/run_f5.log" 2>/dev/null ;;
  [1-9])
    exec 9> "$LOG/run_f5.lock"; flock -n 9 || { echo "another run_f5.sh is active"; exit 1; }
    if [ ! -e "$LOG/f5-kadid-public.done" ]; then
      [ -e "$OUT/f5-kadid-public.json" ] || "$PY" code/poolfr.py adopt f5-kadid-public cfanet_fr_kadid_res50 >> "$LOG/f5-kadid-public.log" 2>&1
      "$PY" code/poolfr.py predict f5-kadid-public live,csiq,tid2013 >> "$LOG/f5-kadid-public.log" 2>&1 && touch "$LOG/f5-kadid-public.done"
    fi
    while read -r l; do
      while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do wait -n; done
      one "$l" </dev/null &  # keeps the lock, so that no second copy starts while a run is active
    done < <(jobs_list)
    wait
    note "ALL JOBS ENDED: $(ls "$LOG"/f5-*.done | wc -l) of 13 complete"; tail -n 1 "$LOG/run_f5.log" ;;
  *) echo "usage: run_f5.sh <1-9>|list|status"; exit 1 ;;
esac
