#!/bin/bash
# Training runs and predictions of the final tests F1 and F2 (protocol: results/exp/design_freeze.md, 2027-01-01). Nothing is scored here.
# bash code/server/run_final.sh <jobs at the same time>      Can be started again: complete runs are skipped, broken runs go on.
# bash code/server/run_final.sh list | status | timing
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$RCME_ROOT"
OUT=results/exp/poolfr CK=results/ckpt/poolfr LOG="$RCME_HOME/logs"
mkdir -p "$OUT" "$CK"
TQ="--bb=topiq --crop=224 --lr=1e-4 --lr_bb=1e-4 --wd=1e-5 --pools=4 --per=4 --anchor=0"
MIX="--data=kadid10k:abs,pipal:rel --crop=256"

jobs_list() {  # tag ::: databases to predict ::: options
  for s in 1 2 3; do
    echo "f1-tq-usual-s$s ::: live,csiq,tid2013,kadid10k ::: --data=pipal:rel $TQ --epochs=18 --loss=usual --seed=$s"
    echo "f1-tq-within-s$s ::: live,csiq,tid2013,kadid10k ::: --data=pipal:rel $TQ --epochs=18 --loss=within --seed=$s"
    echo "f1-cx-usual-s$s ::: live,csiq,tid2013,kadid10k ::: --data=pipal:rel --crop=256 --epochs=2 --pools=8 --per=1 --anchor=0 --loss=usual --seed=$s"
    echo "f1-cx-within-s$s ::: live,csiq,tid2013,kadid10k ::: --data=pipal:rel --crop=256 --epochs=2 --pools=2 --per=4 --anchor=0 --loss=within --seed=$s"
    echo "f2-split-s$s ::: live,csiq,tid2013 ::: $MIX --epochs=2 --pools=2 --per=4 --anchor=1 --loss=split --seed=$s"
    echo "f2-usual-s$s ::: live,csiq,tid2013 ::: $MIX --epochs=2 --pools=8 --per=1 --anchor=0 --loss=usual --seed=$s"
    echo "f2-usualp-s$s ::: live,csiq,tid2013 ::: $MIX --epochs=2 --pools=2 --per=4 --anchor=0 --loss=usual --seed=$s"
    echo "f2-kadid-s$s ::: live,csiq,tid2013 ::: --data=kadid10k:abs --crop=256 --epochs=6 --pools=8 --per=1 --anchor=0 --loss=usual --seed=$s"
  done
}

note() { echo "$(date '+%F %T') $*" >> "$LOG/run_final.log"; }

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
    tail -n 5 "$LOG/run_final.log" 2>/dev/null ;;
  timing)  # short trial runs on the GPU, not scored: 300 training steps, then KADID-10k predicted (by the models not trained on it)
    export POOLFR_DRY=300
    for k in "tq --data=pipal:rel $TQ --loss=within" "cx --data=pipal:rel --crop=256 --pools=2 --per=4 --anchor=0 --loss=within" \
             "mx $MIX --pools=2 --per=4 --anchor=1 --loss=split"; do
      set -- $k; t=$1; shift
      echo "== $t"; "$PY" code/poolfr.py train "$@" --epochs=1 --predict=kadid10k --tag=$t 2>&1 | grep -v Warning | tail -n 8
    done ;;
  [1-9])
    exec 9> "$LOG/run_final.lock"; flock -n 9 || { echo "another run_final.sh is active"; exit 1; }
    if [ ! -e "$LOG/f1-public.done" ]; then
      [ -e "$OUT/f1-public.json" ] || "$PY" code/poolfr.py adopt f1-public cfanet_fr_pipal_res50 >> "$LOG/f1-public.log" 2>&1
      "$PY" code/poolfr.py predict f1-public live,csiq,tid2013,kadid10k >> "$LOG/f1-public.log" 2>&1 && touch "$LOG/f1-public.done"
    fi
    while read -r l; do
      while [ "$(jobs -rp | wc -l)" -ge "$1" ]; do wait -n; done
      one "$l" </dev/null &  # keeps the lock, so that no second copy starts while a run is active
    done < <(jobs_list)
    wait
    note "ALL JOBS ENDED: $(ls "$LOG"/f[12]-*.done | wc -l) of 25 complete"; tail -n 1 "$LOG/run_final.log" ;;
  *) echo "usage: run_final.sh <1-9>|list|status|timing"; exit 1 ;;
esac
