#!/bin/bash
# Reproduces every number, table and figure of the paper. Run from anywhere: bash code/reproduce.sh
# Steps 1-2 need a GPU (feature extraction, ~0.7 s per image pair on an RTX 4060 Laptop GPU);
# steps 3-6 run mostly on the CPU (3-9 min per split and database with N_JOBS=5).
# Run one step at a time on a laptop: extraction and training compete for the GPU and the disk.
set -e
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 N_JOBS=${N_JOBS:-5}
export OMP_NUM_THREADS=$N_JOBS MKL_NUM_THREADS=$N_JOBS
DBS=live,csiq,tid2013,kadid10k
mkdir -p results/logs

# 1. data (IQA-PyTorch mirror on Hugging Face) -> data/
python code/download_data.py data/raw data

# 2. frozen features -> results/features/<db>.pkl, <db>_extra.pkl, <db>_err.pkl
python code/extract.py $DBS
python code/extract_extra.py $DBS
python code/extract_err.py $DBS 4

# 3. training-free metrics and intra-database results (10 reference-disjoint splits)
for db in live csiq tid2013 kadid10k; do
  python code/run_exp.py zeroshot $db
  python code/run_exp.py intra $db 10
done
# same test splits, 60 % instead of 80 % of the references for training (last row of the intra-database table)
python code/intra60.py tid2013,kadid10k,csiq,live 10 --fresh

# 4. cross-database (train on KADID-10k), full model and two feature ablations
python code/run_exp.py cross kadid10k live,csiq,tid2013
python code/run_exp.py cross kadid10k live,csiq,tid2013 pix+dfr+nr+col+err
python code/run_exp.py cross kadid10k live,csiq,tid2013 pix+dfr+nr+clip+dino

# 5. ablations: feature groups (single CatBoost head) and fusion rules (from saved predictions)
for db in live csiq tid2013; do python code/abl_feat.py $db 10 --fresh; done
python code/abl_feat.py kadid10k 5 --fresh
python code/refuse.py $DBS

# 6. TID2013 per-type analysis (single CatBoost head on the challenge groups and on all groups), then tables and figures
python code/analyze_types.py tid2013 pix,dfr,nr,clip,dino 10 > results/logs/types_tid_challenge.log
python code/analyze_types.py tid2013 pix,dfr,nr,clip,dino,col,err 10 > results/logs/types_tid_all.log
python code/make_tables.py
echo "done: tables in paper/tables, figures in paper/figures"
