# Code

Run every script from the repository root, e.g. `python code/run_exp.py intra tid2013 10`.
Paths default to folders inside the repository and can be overridden with environment variables:
`IQA_DATA` (datasets, default `data/`), `RCME_FEATURES` (feature cache, default `results/features/`),
`RCME_TABLES` and `RCME_FIGURES` (outputs of `make_tables.py`, default `paper/tables/` and `paper/figures/`).
Other variables: `N_JOBS` (CPU threads per learner, default 6), `INNER_FOLDS` (default 3), `RCME_SEED0` (first split seed, default 0),
`TORCH_THREADS` and `LOADER_THREADS` (feature extraction).

| File | Purpose |
|---|---|
| `download_data.py` | downloads LIVE, CSIQ, TID2013 and KADID-10k (IQA-PyTorch mirror on Hugging Face) |
| `datasets.py` | loaders; scores oriented so that higher = better |
| `features.py` | frozen feature extractors for the pix, dfr, nr, clip and dino groups |
| `features_extra.py` | col group (signed colour/contrast statistics), extra pix metrics (NLPD, DSS, IW-SSIM), untrained-DISTS VGG statistics (ablation only) |
| `features_err.py` | err group (error-distribution and reference-content statistics, CPU only) |
| `extract.py`, `extract_extra.py`, `extract_err.py` | cache features to `results/features/<db>.pkl`, `<db>_extra.pkl`, `<db>_err.pkl` |
| `extract_more.py` | kad group (TOPIQ-FR, DISTS and WaDIQaM-FR trained on KADID-10k; not for KADID-10k itself) and the rejected group mor, to `<db>_more.pkl` |
| `check_overlap.py` | SIFT check that KADID-10k shares no reference photograph with LIVE, CSIQ or TID2013 |
| `model.py` | the 17 tabular RCME heads and the fusion, fitted on the training split only: dense ridge meta-features, regressor pool, view heads, rank-MLP, bagged ensemble selection |
| `run_exp.py` | zero-shot, intra-database and cross-database experiments (saves per-split predictions) |
| `intra60.py` | intra-database results with 60 % instead of 80 % training references (same test splits) |
| `fr_nets.py` | siamese full-reference networks (ConvNeXt-T, DINOv2 ViT-S) trained on KADID-10k folds; saves scores and embeddings |
| `livem_check.py` | development check on LIVE Multiply Distorted (`datasets.livem`, never a benchmark) that rejected a further cross-database network (see `results/exp/design_freeze.md`) |
| `fr_split.py` | the same network trained inside every split of one database (one per inner fold; test images get the mean of the three); resumes per network |
| `tabpfn_head.py` | TabPFN v2 head (needs the environment of `requirements-tabpfn.txt`) |
| `tabicl_head.py` | TabICLv2 head (needs the environment of `requirements-tabicl.txt`) |
| `emb_head.py` | support vector regression on the ConvNeXt-T embeddings |
| `stack_net.py` | final model: bagged selection over the tabular heads, TabPFN, TabICL and the embedding head; without `--final` only inner-fold scores are printed; `--out=<name>` writes `results/exp/<name>.json` |
| `cross_net.py` | cross-database heads trained on KADID-10k (tabular, TabPFN, fine-tuned TOPIQ-FR) and the equal-weight mean of any set of heads |
| `net_head.py` | fine-tuned TOPIQ-FR head; used by `cross_net.py`, not adopted for the intra-database model; `--test-only` gives the same-split TOPIQ-FR baseline |
| `paired_tests.py` | paired tests on the ten KADID-10k splits (corrected resampled t-test, Wilcoxon) between RCME, its network variant, the split networks and the TOPIQ-FR baseline |
| `fr_finetune.py` | fine-tunes a KADID-10k network on the training references of every split; tested on inner folds and not adopted |
| `cooldown.py` | pauses GPU jobs while the GPU is hotter than `GPU_MAX_TEMP` (default 83) |
| `features_vis.py`, `extract_vis.py` | visibility features; tested on inner folds and not adopted |
| `abl_feat.py` | feature-group ablation with a single CatBoost head (skips finished configurations; `--fresh` recomputes) |
| `refuse.py` | fusion ablation from the saved per-split predictions (no refitting) |
| `analyze_types.py` | per-distortion-type error analysis |
| `residuals.py` | share of the remaining error explained by distortion type and by reference image (LIVE, CSIQ), from saved out-of-fold predictions |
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
| features (GPU) | `python code/extract_more.py live,csiq,tid2013` | `results/features/<db>_more.pkl` |
| training-free metrics | `python code/run_exp.py zeroshot <db>` | `results/exp/zeroshot_<db>.json` |
| tabular heads | `python code/run_exp.py intra <db> 10` | `results/exp/intra_<db>.json`, `results/exp/preds/` |
| networks trained on KADID-10k (GPU) | `python code/fr_nets.py cnxt 6 320`, `dinos 6 320` | `results/exp/cross_heads/fr-*.npz`, `results/features/fremb_*.npz` |
| TabPFN head (GPU) | `python code/tabpfn_head.py <db> all pix+dfr+nr+clip+dino+col+err+kad --emb=cnxt-e6-c320 --pca=16` (KADID-10k: without `+kad` and the options) | `results/exp/preds_net/` |
| TabICL head (GPU) | `python code/tabicl_head.py <db> all pix+dfr+nr+clip+dino+col+err+kad` (KADID-10k: without `+kad`) | `results/exp/preds_net/` |
| embedding head | `python code/emb_head.py <db> cnxt-e6-c320` (not for KADID-10k) | `results/exp/preds_net/` |
| final intra-database model | `python code/stack_net.py <db> intra tabpfn-kad-emb3p16,tabicl-kad,emb-cnxt3 --final` (KADID-10k: `tabpfn-base,tabicl-base`) | `results/exp/intranet_<db>.json` |
| KADID-10k with a network trained on each split (GPU, ~1.7 h per split) | `python code/fr_split.py kadid10k all cnxt 6 320`, then `python code/stack_net.py kadid10k intra tabpfn-base,tabicl-base,fs-cnxt-e6-c320 --final --out=intranet_fs_kadid10k` | `results/exp/preds_net/kadid10k_fs-*.npz`, `results/exp/intranet_fs_kadid10k.json` |
| the same on ten further splits | the steps above with `RCME_SEED0=10` | `results/exp/seeds10/` |
| cross-database heads | `python code/cross_net.py tabpfn`, `net 6 320 2`; `python code/tabicl_head.py cross` | `results/exp/cross_heads/` |
| final cross-database model | `python code/cross_net.py combine tabpfn tabicl net-e6-c320-f2 fr-cnxt-e6-c320 fr-dinos-e6-c320 --final` | `results/exp/crossnet_kadid10k.json` |
| cross-database, tabular heads only | `python code/run_exp.py cross kadid10k live,csiq,tid2013 [groups]` | `results/exp/cross_kadid10k[_groups].json`, `results/exp/preds/cross_*.npz` |
| intra-database, 60 % training | `python code/intra60.py live,csiq,tid2013,kadid10k 10 --fresh` | `results/exp/intra60_<db>.json`; final model (every step with `--train60`): `intranet60_<db>.json` |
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
* Predictions depend slightly on the number of CPU threads, which changes the order of floating-point sums. The shipped TabPFN
  predictions were computed with `OMP_NUM_THREADS=2`, which `reproduce.sh` also sets, and are reproduced exactly with it (checked on one split of LIVE and of CSIQ). With 5 threads, single predictions on
  LIVE change by up to 0.3 (labels span 114 points) and the correlations of the head in the fourth decimal. The Huber head varies in the same way.
* Metrics trained on KADID-10k (TOPIQ-FR default checkpoint, DISTS, WaDIQaM-FR) form the group kad. Only the TabPFN and
  TabICL heads use it, only on LIVE, CSIQ and TID2013; the same holds for the networks of `fr_nets.py`. Both make KADID-10k an
  auxiliary training database for these three; `refuse.py` also reports the results without them.
* The col and err groups, view heads and fusion rule were designed after diagnostics on splits 0-4 of the
  same protocol. All later parts were chosen on inner folds of the training references only, in three stages; each design was
  written down (`results/exp/design_freeze.md`) before the test splits were scored with it. The paper discloses this.
