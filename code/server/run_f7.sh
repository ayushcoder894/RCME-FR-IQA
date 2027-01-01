#!/bin/bash
# Training runs and predictions of the controlled experiment F7 (protocol: results/exp/design_freeze.md, 2027-01-01). Nothing is scored here.
# bash code/server/run_f7.sh <jobs at the same time>      Can be started again: complete parts are skipped, broken runs go on.
# bash code/server/run_f7.sh list | status
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$RCME_ROOT"
OUT=results/exp/poolfr CK=results/ckpt/poolfr LOG="$RCME_HOME/logs"
mkdir -p "$OUT" "$CK"

CX="--data=kadid10k:rel --crop=256 --anchor=0 --epochs=11"
U="--loss=usual --pools=8 --per=1" W="--loss=within --pools=2 --per=4"

jobs_list() {  # tag ::: databases to predict ::: options      (the word rel after the database has no effect with these two losses)
  for s in 1 2 3; do for d in d10 d0; do
    echo "f7-usual-rel-$d-s$s ::: live,csiq,tid2013 ::: $CX $U --rows=$d-s$s --level=0 --seed=$s"
    echo "f7-within-rel-$d-s$s ::: live,csiq,tid2013 ::: $CX $W --rows=$d-s$s --level=0 --seed=$s"
    echo "f7-usual-abs-$d-s$s ::: live,csiq,tid2013 ::: $CX $U --rows=$d-s$s --level=1 --seed=$s"
  done; done
}

note() { echo "$(date '+%F %T') $*" >> "$LOG/run_f7.log"; }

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
    tail -n 5 "$LOG/run_f7.log" 2>/dev/null ;;
  [1-9])
    exec 9> "$LOG/run_f7.lock"; flock -n 9 || { echo "another run_f7.sh is active"; exit 1; }
    while read -r l; do
      while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do wait -n; done
      one "$l" </dev/null &  # keeps the lock, so that no second copy starts while a run is active
    done < <(jobs_list)
    wait
    note "ALL JOBS ENDED: $(ls "$LOG"/f7-*.done | wc -l) of 18 complete"; tail -n 1 "$LOG/run_f7.log" ;;
  *) echo "usage: run_f7.sh <1-9>|list|status"; exit 1 ;;
esac
