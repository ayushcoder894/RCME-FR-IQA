# Code

Run every script from the repository root, e.g. `python code/run_exp.py intra tid2013 10`.
Paths default to folders inside the repository and can be overridden with environment variables:
`IQA_DATA` (datasets, default `data/`), `RCME_FEATURES` (feature cache, default `results/features/`),
`RCME_TABLES` and `RCME_FIGURES` (outputs of `make_tables.py`, default `paper/tables/` and `paper/figures/`).
Other variables: `N_JOBS` (CPU threads per learner, default 6), `INNER_FOLDS` (default 3),
`TORCH_THREADS` and `LOADER_THREADS` (feature extraction).

| File | Purpose |
|---|---|
| `download_data.py` | downloads LIVE, CSIQ, TID2013 and KADID-10k (IQA-PyTorch mirror on Hugging Face) |
| `datasets.py` | loaders; scores oriented so that higher = better |
| `features.py` | frozen feature extractors for the pix, dfr, nr, clip and dino groups |
| `features_extra.py` | col group (signed colour/contrast statistics), extra pix metrics (NLPD, DSS, IW-SSIM), untrained-DISTS VGG statistics (ablation only) |
| `features_err.py` | err group (error-distribution and reference-content statistics, CPU only) |
| `extract.py`, `extract_extra.py`, `extract_err.py` | cache features to `results/features/<db>.pkl`, `<db>_extra.pkl`, `<db>_err.pkl` |
| `model.py` | RCME, fitted on the training split only: dense ridge meta-features, regressor pool, view heads, rank-MLP, bagged ensemble selection |
| `run_exp.py` | zero-shot, intra-database and cross-database experiments (saves per-split predictions) |
| `intra60.py` | intra-database results with 60 % instead of 80 % training references (same test splits) |
| `abl_feat.py` | feature-group ablation with a single CatBoost head (skips finished configurations; `--fresh` recomputes) |
| `refuse.py` | fusion ablation from the saved per-split predictions (no refitting) |
| `analyze_types.py` | per-distortion-type error analysis |
| `make_tables.py` | LaTeX tables and figures of the paper, from `results/` |
| `diag.py`, `cmp_cfg.py`, `cmp_fusion.py` | development diagnostics (run on splits 0-4 while designing col, err, view heads and fusion) |
| `reproduce.sh` | the complete pipeline, in order |
| `run_queue.sh` | runs a list of commands one after another (we started it with below-normal CPU priority) |

## Pipeline

| Step | Command | Output |
|---|---|---|
| data | `python code/download_data.py data/raw data` | `data/` |
| features (GPU) | `python code/extract.py live,csiq,tid2013,kadid10k` | `results/features/<db>.pkl` |
| | `python code/extract_extra.py live,csiq,tid2013,kadid10k` | `results/features/<db>_extra.pkl` |
| features (CPU) | `python code/extract_err.py live,csiq,tid2013,kadid10k 4` | `results/features/<db>_err.pkl` |
| training-free metrics | `python code/run_exp.py zeroshot <db>` | `results/exp/zeroshot_<db>.json` |
| intra-database | `python code/run_exp.py intra <db> 10` | `results/exp/intra_<db>.json`, `results/exp/preds/` |
| cross-database | `python code/run_exp.py cross kadid10k live,csiq,tid2013 [groups]` | `results/exp/cross_kadid10k[_groups].json` |
| intra-database, 60 % training | `python code/intra60.py live,csiq,tid2013,kadid10k 10 --fresh` | `results/exp/intra60_<db>.json` |
| feature ablation | `python code/abl_feat.py <db> 10 --fresh` (KADID-10k: 5 splits) | `results/exp/ablate_feat_<db>.json` |
| fusion ablation | `python code/refuse.py live,csiq,tid2013,kadid10k` | `results/exp/fusion_ablation.json` |
| TID2013 per-type baseline | `python code/analyze_types.py tid2013 pix,dfr,nr,clip,dino 10` | `results/logs/types_tid_challenge.log` |
| TID2013 per-type, all groups | `python code/analyze_types.py tid2013 pix,dfr,nr,clip,dino,col,err 10` | `results/logs/types_tid_all.log` |
| tables and figures | `python code/make_tables.py` | `paper/tables/`, `paper/figures/` |

## Protocol

* 10 random splits with 80 % / 20 % of the **reference images** (no content overlap). We report the mean
  (and median) SROCC and PLCC; PLCC is computed after the 4-parameter logistic mapping.
* All learned parts (dense ridge meta-features, quantile scaler, regressors, view heads, rank-MLP early
  stopping, ensemble weights) are fitted on the training portion only; fusion weights use reference-disjoint inner folds.
* DISTS and the default TOPIQ-FR checkpoint are excluded from the benchmark features because they were
  trained on KADID-10k; the PIPAL-trained TOPIQ-FR checkpoint is used instead.
* The col and err groups, view heads and fusion rule were designed after diagnostics on splits 0-4 of the
  same protocol; the paper discloses this.
