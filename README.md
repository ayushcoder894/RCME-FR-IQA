# RCME: Frozen Features and Tabular Foundation Models for Full-Reference IQA

Code and results for the paper

> **Frozen Features and Tabular Foundation Models for Full-Reference Image Quality Assessment**
> M. P. S. Bhatia, Ayush Gupta, Jaynab and Tanish. Netaji Subhas University of Technology, New Delhi. Manuscript, 2026.

The paper extends RCME, our 2nd-place entry in the LoViF 2026 Challenge on Human-oriented Semantic Image Quality
Assessment (CVPR 2026 Workshops; final score 0.8711, 0.0013 behind the winner). The original challenge
submission is [`final_code_8711.py`](final_code_8711.py) (also at
[LoViF_2026_Submission](https://github.com/ayushcoder894/LoViF_2026_Submission)).

RCME describes a reference/distorted image pair with **frozen** features and maps them to quality with a
stacked ensemble of tabular models. No image network is trained or fine-tuned on the database on which it is evaluated:
the public backbones stay frozen, and the few networks that we train ourselves see KADID-10k only. A separate variant for
KADID-10k adds a ConvNeXt-T network trained inside every split (`code/fr_split.py`, see Results).

* **Features (119 scalars, 7 groups):** classical fidelity metrics (`pix`), learned FR metrics (`dfr`),
  no-reference priors (`nr`), CLIP distances with text-anchored quality drift (`clip`), DINOv2
  patch-similarity statistics (`dino`), signed colour/contrast statistics (`col`) and error-distribution
  statistics (`err`). Six dense CLIP/DINOv2 blocks are added as out-of-fold ridge meta-features.
* **Auxiliary features (`kad`, 3 scalars):** TOPIQ-FR, DISTS and WaDIQaM-FR trained on KADID-10k. Used only on LIVE,
  CSIQ and TID2013, which share no reference photograph with KADID-10k (`code/check_overlap.py`). This makes KADID-10k
  an additional training database for these three; results without it are reported too.
* **Network embeddings (`emb`):** three ConvNeXt-T full-reference networks trained on KADID-10k (`code/fr_nets.py`). Their scores
  and embeddings are used on LIVE, CSIQ and TID2013 only, like `kad`.
* **TabPFN v2 and TabICLv2 heads:** pre-trained tabular transformers ([Hollmann et al., Nature 2025](https://doi.org/10.1038/s41586-024-08328-6);
  [Qu et al., 2026](https://arxiv.org/abs/2602.11139)), used frozen with the training rows as context.
* **Embedding head:** support vector regression on the network embeddings.
* **Regressors (17 further heads):** CatBoost, XGBoost, LightGBM, SVR, ridge, Bayesian ridge, k-NN, random forest,
  extra trees, Huber, a pairwise-ranking MLP, and six view heads trained on feature subsets.
* **Fusion:** bagged forward ensemble selection on reference-disjoint inner out-of-fold predictions.

## Results

Mean over 10 random 80/20 splits of the **reference images** (no content overlap between training and test).
PLCC is computed after a 4-parameter logistic mapping.

| Database | SROCC | PLCC | std (SROCC / PLCC) |
|---|---|---|---|
| LIVE | 0.985 | 0.986 | 0.002 / 0.001 |
| CSIQ | 0.977 | 0.981 | 0.003 / 0.003 |
| TID2013 | 0.969 | 0.974 | 0.005 / 0.004 |
| TID2013, without KADID-10k as auxiliary data | 0.965 | 0.971 | |
| KADID-10k | 0.968 | 0.970 | 0.002 / 0.002 |
| KADID-10k, with a network trained on each split | 0.971 | 0.973 | 0.002 / 0.002 |

With 60 % instead of 80 % of the references for training (the share most published methods use) and the same test references:
LIVE 0.985 / 0.985, CSIQ 0.977 / 0.982, TID2013 0.966 / 0.971, KADID-10k 0.967 / 0.968.

On ten further splits that were not used during development (seeds 10 to 19, scored once):
LIVE 0.984 / 0.985, CSIQ 0.978 / 0.983, TID2013 0.967 / 0.973, KADID-10k 0.968 / 0.970.

Among the peer-reviewed methods we compare with, RCME has the highest mean scores on KADID-10k. The margin of about 0.005 is small:
the next best method, BPCLIP, reports a standard deviation of 0.013 over its own splits. On LIVE, CSIQ and
TID2013 it is 0.003 to 0.006 SROCC below the best published results. The variant with a ConvNeXt-T network trained inside each
split of KADID-10k (chosen on training data only, scored once) is better than the frozen-feature model on all ten splits and
0.008 / 0.009 above BPCLIP; the networks alone already reach 0.970 / 0.971. Paired over the ten splits
(`code/paired_tests.py`, corrected resampled t-test), the variant beats the networks alone (p = 0.035 / 0.025) and the
frozen-feature model (p < 0.001), while the networks alone are not significantly better than the frozen-feature model
(p = 0.11 / 0.17). A same-split baseline, TOPIQ-FR fine-tuned from its PIPAL checkpoint on each of our ten
splits (`net_head.py --test-only`), reaches 0.966 / 0.967: the variant beats it on all ten splits (p = 0.002 / 0.001), the
frozen-feature model on eight of ten (not significant, p = 0.16 / 0.12). The same per-split network recipe applied to TID2013
lowered the inner-fold score (0.9650 -> 0.9648 SROCC) and was rejected without scoring the test references.

Cross-database, trained on all of KADID-10k and tested without retraining (SROCC / PLCC):
LIVE 0.975 / 0.958, CSIQ 0.970 / 0.967, TID2013 0.922 / 0.926. This model is the equal-weight mean of TabPFN, TabICL and three
full-reference networks (TOPIQ-FR, ConvNeXt-T, DINOv2 ViT-S), all trained on KADID-10k only.

Comparisons with published methods, ablations and per-distortion analyses are in the paper. All numbers
can be regenerated from the files in [`results/`](results) with `python code/make_tables.py`.

## Setup

```bash
git clone https://github.com/ayushcoder894/RCME-FR-IQA.git
cd RCME-FR-IQA
# install PyTorch for your CUDA version first: https://pytorch.org/get-started/
pip install -r requirements.txt
```

The TabPFN and TabICL heads need an environment each; see [`requirements-tabpfn.txt`](requirements-tabpfn.txt) and
[`requirements-tabicl.txt`](requirements-tabicl.txt).

Pretrained weights (CLIP ViT-L/14 and ViT-B/16, DINOv2 ViT-L/14, LPIPS, PieAPP, TOPIQ-FR-PIPAL, MUSIQ,
CLIP-IQA, NLPD, DISTS, WaDIQaM-FR, ConvNeXt-T, DINOv2 ViT-S/14, TabPFN v2, TabICLv2) are downloaded automatically by `open_clip`, `timm`, `pyiqa`,
`tabpfn` and `tabicl` on first use.
We used Python 3.11, one RTX 4060 Laptop GPU (8 GB) and a 14-core laptop CPU.

## Datasets

The images are **not** included in this repository. All four benchmark databases are public:

| Database | References | Distorted images | Distortion types | Official page | Folder under `data/` |
|---|---|---|---|---|---|
| LIVE IQA Release 2 | 29 | 779 | 5 | [live.ece.utexas.edu](https://live.ece.utexas.edu/research/quality/subjective.htm) | `LIVEIQA_release2/` |
| CSIQ | 30 | 866 | 6 | [s2.smu.edu/~eclarson/csiq.html](https://s2.smu.edu/~eclarson/csiq.html) | `CSIQ/` |
| TID2013 | 25 | 3000 | 24 | [ponomarenko.info/tid2013.htm](https://www.ponomarenko.info/tid2013.htm) | `tid2013/` |
| KADID-10k | 81 | 10125 | 25 | [database.mmsp-kn.de](https://database.mmsp-kn.de/kadid-10k-database.html) | `kadid10k/` |

The easiest way to get all four in the layout the loaders expect is the
[IQA-PyTorch mirror on Hugging Face](https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets)
(`live.tgz`, `csiq.tgz`, `tid2013.tgz`, `kadid10k.tgz`):

```bash
python code/download_data.py data/raw data     # downloads and extracts into data/
```

Another location can be used with `IQA_DATA=/path/to/data`. If you download from the official pages
instead, the label files expected by [`code/datasets.py`](code/datasets.py) are the ones shipped in the mirror
(`CSIQ/csiq_label.txt`, `LIVEIQA_release2/dmos_realigned.mat` and `refnames_all.mat`,
`tid2013/mos_with_names.txt`, `kadid10k/dmos.csv`).

The SeIQA dataset of the LoViF 2026 challenge is distributed by the challenge organisers and is not needed
for the benchmark experiments. It is used only by `final_code_8711.py`.

Please cite the original papers of the databases you use.

## Reproduce

```bash
bash code/reproduce.sh                   # reuses the predictions shipped in results/exp
bash code/reproduce.sh --from-scratch    # sets them aside and computes everything again
```

runs the whole pipeline: data download, feature extraction (GPU), intra- and cross-database experiments,
ablations, tables and figures. The steps and their outputs are listed in [`code/README.md`](code/README.md).
Feature extraction takes about 1 s per image pair on a laptop GPU with 8 GB (up to 4 s for the larger images of LIVE). Training the tabular heads takes 3 to 9 minutes per split and database,
almost entirely on the CPU; TabPFN and TabICL add seconds to minutes on the GPU. Training the networks on KADID-10k takes
about 25 minutes per network and is done once.

**Without a GPU or the datasets**, the tables and the scatter figure can be rebuilt from the shipped
results:

```bash
python code/make_tables.py      # writes paper/tables/*.tex and paper/figures/*.pdf
```

## What is in `results/`

| Path | Content |
|---|---|
| `results/exp/intranet_<db>.json` | **final model**: per-split test predictions, metrics and ensemble weights (10 splits) |
| `results/exp/intranet60_<db>.json`, `intra60_<db>.json` | the same with 60 % training references: final model, and the 17 tabular heads alone |
| `results/exp/intra_<db>.json` | the 17 tabular heads alone, with per-head scores |
| `results/exp/seeds10/` | the final model on ten further splits (seeds 10 to 19) that played no part in its design |
| `results/exp/crossnet_kadid10k.json` | cross-database results of the final model |
| `results/exp/cross_kadid10k*.json` | cross-database results of the tabular heads alone (all features and two feature ablations) |
| `results/exp/cross_heads/`, `results/exp/preds_net/` | saved predictions of the TabPFN, TabICL, embedding and network heads, including variants that were tested and not adopted |
| `results/exp/design_freeze.md` | the later design stages and the rejected alternatives, each written before the test splits were scored with it |
| `results/exp/zeroshot_<db>.json` | training-free metrics on the whole database |
| `results/exp/ablate_feat_<db>.json` | feature-group ablation with a single CatBoost head |
| `results/exp/fusion_ablation.json` | fusion-rule and head-set ablation |
| `results/exp/preds/intra_<db>_s<i>.npz` | inner out-of-fold and test predictions of all heads for each split (input of `refuse.py`) |
| `results/exp/residuals.json` | residual analysis on LIVE and CSIQ (`code/residuals.py`) |
| `results/exp/tid_types.json`, `per_distortion.json` | per-distortion summaries written by `make_tables.py` |
| `results/exp/diag_*.json`, `cmp_tid2013.json`, `fusion_csiq.json`, `fusion_tid2013.json`, `intra_csiq_v1challenge.json` | development runs (see the protocol notes below) |
| `results/labels/<db>.npz` | subjective scores, distortion types, reference ids and file names |
| `results/logs/types_tid_challenge.log`, `types_tid_all.log` | per-type SROCC of a single CatBoost head on TID2013 (challenge groups / all groups) |

The cached features (1.4 GB) are not in the repository. `code/reproduce.sh` recreates them.

## Protocol notes

* All learned parts (meta-features, quantile scaling, regressors, view heads, MLP early stopping, ensemble
  weights) are fitted on the training portion of each split, with reference-disjoint inner folds. Test
  labels are used only for scoring and for the logistic mapping before PLCC.
* We train on 80 % of the references. Most published FR-IQA models train on 60 % and validate on 20 %, so compare
  small differences with care.
* DISTS, WaDIQaM-FR and the default TOPIQ-FR checkpoint were trained on KADID-10k. They form the separate group `kad`,
  which is never used for KADID-10k itself or in the cross-database experiments.
* The `col` and `err` groups, the view heads and the fusion rule were designed after diagnostics on splits
  0-4 of the same protocol (`code/diag.py`, `code/cmp_cfg.py`, `code/cmp_fusion.py`). The intra-database
  numbers are therefore not an untouched test of the final design. All later parts (TabPFN, TabICL, `kad`, `emb`) were chosen on
  inner folds of the training references only, in three stages, and the test splits were scored once after each stage (KADID-10k only after the last). The paper
  discloses this.

## Citation

A BibTeX entry will be added once the paper is published.

## License

[MIT](LICENSE) for the code. **Built with PriorLabs-TabPFN.** This repository contains no TabPFN or TabICL weights or source code; both are installed separately and have their own licences (Prior Labs License 1.1, i.e.
Apache 2.0 with an attribution requirement, and BSD-3-Clause). Under the Prior Labs License, a distributed model that was built with
TabPFN must have a name that starts with "TabPFN"; the challenge version of RCME does not use TabPFN. The benchmark databases have their own licences (see [Datasets](#datasets)) and are not redistributed here.
