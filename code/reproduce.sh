#!/bin/bash
# Reproduces every number, table and figure of the paper. Run from anywhere: bash code/reproduce.sh [--from-scratch]
# The prediction files shipped in results/exp are reused where they exist (an interrupted run continues in the same way).
# --from-scratch moves them to results/exp_shipped_<time> first, so that everything is computed again.
# Steps 1-2 need a GPU (feature extraction, ~1 s per image pair on an RTX 4060 Laptop GPU with 8 GB, up to 4 s for the larger images of LIVE);
# steps 3-6 run mostly on the CPU (3-9 min per split and database with N_JOBS=5).
# Run one step at a time on a laptop: extraction and training compete for the GPU and the disk.
set -e
cd "$(dirname "$0")/.."
if [ "$1" = --from-scratch ] && [ -d results/exp ]; then mv results/exp "results/exp_shipped_$(date +%s)"; fi
export PYTHONUNBUFFERED=1 N_JOBS=${N_JOBS:-5}
export OMP_NUM_THREADS=$N_JOBS MKL_NUM_THREADS=$N_JOBS
DBS=live,csiq,tid2013,kadid10k
BASE=pix+dfr+nr+clip+dino+col+err
KAD=$BASE+kad; EMB='--emb=cnxt-e6-c320 --pca=16'; FULL=tabpfn-kad-emb3p16,tabicl-kad,emb-cnxt3
# Pythons of the environments with TabPFN and TabICL (see requirements-tabpfn.txt, requirements-tabicl.txt); override with TABPFN_PY=/path/to/python
TABPFN_PY=${TABPFN_PY:-.venv_tabpfn/bin/python}
TABICL_PY=${TABICL_PY:-.venv_tabicl/bin/python}
"$TABPFN_PY" -c "import tabpfn" || { echo "TabPFN environment not found: see requirements-tabpfn.txt"; exit 1; }
"$TABICL_PY" -c "import tabicl" || { echo "TabICL environment not found: see requirements-tabicl.txt"; exit 1; }
# the shipped TabPFN predictions were computed with two CPU threads (see code/README.md)
run_tabpfn() { OMP_NUM_THREADS=2 "$TABPFN_PY" "$@"; }
mkdir -p results/logs

# 1. data (IQA-PyTorch mirror on Hugging Face) -> data/
python code/download_data.py data/raw data

# 2. frozen features -> results/features/<db>.pkl, <db>_extra.pkl, <db>_err.pkl
python code/extract.py $DBS
python code/extract_extra.py $DBS
python code/extract_err.py $DBS 4
# metrics trained on KADID-10k (group kad), for the other three databases only; check_overlap.py verifies that no photograph is shared
python code/extract_more.py live,csiq,tid2013
python code/check_overlap.py
# full-reference networks trained on KADID-10k folds: scores and embeddings (ConvNeXt-T: auxiliary features; both: cross-database model)
python code/fr_nets.py cnxt 6 320
python code/fr_nets.py dinos 6 320

# 3. training-free metrics, the 17 tabular heads (10 reference-disjoint splits), the TabPFN head and their fusion
for db in live csiq tid2013 kadid10k; do
  python code/run_exp.py zeroshot $db
  python code/run_exp.py intra $db 10
done
for db in live csiq tid2013; do
  run_tabpfn code/tabpfn_head.py $db all $KAD $EMB
  "$TABICL_PY" code/tabicl_head.py $db all $KAD
  python code/emb_head.py $db cnxt-e6-c320
  python code/stack_net.py $db intra $FULL --final
  run_tabpfn code/tabpfn_head.py $db all $BASE        # ablation: no auxiliary data
  "$TABICL_PY" code/tabicl_head.py $db all $BASE
  run_tabpfn code/tabpfn_head.py $db all $KAD         # ablation: no network embeddings
done
run_tabpfn code/tabpfn_head.py kadid10k all $BASE
"$TABICL_PY" code/tabicl_head.py kadid10k all $BASE
python code/stack_net.py kadid10k intra tabpfn-base,tabicl-base --final
# KADID-10k variant with a ConvNeXt-T network trained inside every split (GPU, about 1.7 h per split; the 4-epoch networks were only compared on the inner folds)
python code/fr_split.py kadid10k all cnxt 6 320
python code/stack_net.py kadid10k intra tabpfn-base,tabicl-base,fs-cnxt-e6-c320 --final --out=intranet_fs_kadid10k
# same-split baseline: TOPIQ-FR (PIPAL checkpoint) fine-tuned on each split (GPU, ~1 h per split), then the paired tests
python code/net_head.py kadid10k all pipal 6 320 --freeze=2 --test-only
python code/paired_tests.py
# the same frozen model on ten further splits (seeds 10-19) -> results/exp/seeds10/
for db in live csiq tid2013; do
  RCME_SEED0=10 python code/run_exp.py intra $db 10
  RCME_SEED0=10 run_tabpfn code/tabpfn_head.py $db all $KAD $EMB
  RCME_SEED0=10 "$TABICL_PY" code/tabicl_head.py $db all $KAD
  RCME_SEED0=10 python code/emb_head.py $db cnxt-e6-c320
  RCME_SEED0=10 python code/stack_net.py $db intra $FULL --final
done
RCME_SEED0=10 python code/run_exp.py intra kadid10k 10
RCME_SEED0=10 run_tabpfn code/tabpfn_head.py kadid10k all $BASE
RCME_SEED0=10 "$TABICL_PY" code/tabicl_head.py kadid10k all $BASE
RCME_SEED0=10 python code/stack_net.py kadid10k intra tabpfn-base,tabicl-base --final
# same test splits, 60 % instead of 80 % of the references for training (row "60% training references" of the intra-database table)
python code/intra60.py tid2013,kadid10k,csiq,live 10 --fresh
for db in live csiq tid2013; do
  run_tabpfn code/tabpfn_head.py $db all $KAD $EMB --train60
  "$TABICL_PY" code/tabicl_head.py $db all $KAD --train60
  python code/emb_head.py $db cnxt-e6-c320 --train60
  python code/stack_net.py $db intra60 tabpfn-kad-emb3p16-t60,tabicl-kad-t60,emb-cnxt3-t60 --final --train60
done
run_tabpfn code/tabpfn_head.py kadid10k all $BASE --train60
"$TABICL_PY" code/tabicl_head.py kadid10k all $BASE --train60
python code/stack_net.py kadid10k intra60 tabpfn-base-t60,tabicl-base-t60 --final --train60

# 4. cross-database (train on KADID-10k): TabPFN, TabICL, fine-tuned TOPIQ-FR and the two networks of step 2, equal-weight mean
run_tabpfn code/cross_net.py tabpfn
"$TABICL_PY" code/tabicl_head.py cross
python code/cross_net.py net 6 320 2
python code/cross_net.py combine tabpfn tabicl net-e6-c320-f2 fr-cnxt-e6-c320 fr-dinos-e6-c320 --final
# tabular heads alone and two feature ablations of them
python code/run_exp.py cross kadid10k live,csiq,tid2013
python code/run_exp.py cross kadid10k live,csiq,tid2013 pix+dfr+nr+col+err
python code/run_exp.py cross kadid10k live,csiq,tid2013 pix+dfr+nr+clip+dino

# 5. ablations: feature groups (single CatBoost head) and fusion rules (from saved predictions)
for db in live csiq tid2013; do python code/abl_feat.py $db 10 --fresh; done
python code/abl_feat.py kadid10k 5 --fresh
python code/refuse.py $DBS
python code/residuals.py live,csiq                        # residual analysis quoted in the discussion

# 6. TID2013 per-type analysis (single CatBoost head on the challenge groups and on all groups), then tables and figures
python code/analyze_types.py tid2013 pix,dfr,nr,clip,dino 10 > results/logs/types_tid_challenge.log
python code/analyze_types.py tid2013 pix,dfr,nr,clip,dino,col,err 10 > results/logs/types_tid_all.log
python code/make_tables.py
echo "done: tables in paper/tables, figures in paper/figures"
