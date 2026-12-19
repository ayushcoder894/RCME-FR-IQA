# RCME: Rank-Consistent Multi-Feature Ensemble for Full-Reference IQA

Code and results for the paper

> **Rank-Consistent Multi-Feature Ensemble for Semantic and Perceptual Full-Reference Image Quality Assessment**
> M. P. S. Bhatia, Ayush Gupta, Jaynab and Tanish. Netaji Subhas University of Technology, New Delhi. Manuscript, 2026.

The paper extends RCME, our 2nd-place entry in the LoViF 2026 Challenge on Human-oriented Semantic Image Quality
Assessment (CVPR 2026 Workshops; final score 0.8711, 0.0013 behind the winner). The original challenge
submission is [`final_code_8711.py`](final_code_8711.py) (also at
[LoViF_2026_Submission](https://github.com/ayushcoder894/LoViF_2026_Submission)).

RCME describes a reference/distorted image pair with **frozen** features and maps them to quality with a
stacked ensemble of tabular regressors. No backbone is fine-tuned, and none of the learned feature
extractors was trained on the evaluation databases.

* **Features (119 scalars, 7 groups):** classical fidelity metrics (`pix`), learned FR metrics (`dfr`),
  no-reference priors (`nr`), CLIP distances with text-anchored quality drift (`clip`), DINOv2
  patch-similarity statistics (`dino`), signed colour/contrast statistics (`col`) and error-distribution
  statistics (`err`). Six dense CLIP/DINOv2 blocks are added as out-of-fold ridge meta-features.
* **Regressors (17 heads):** CatBoost, XGBoost, LightGBM, SVR, ridge, Bayesian ridge, k-NN, random forest,
  extra trees, Huber, a pairwise-ranking MLP, and six view heads trained on feature subsets.
* **Fusion:** bagged forward ensemble selection on reference-disjoint inner out-of-fold predictions.

## Results

Mean over 10 random 80/20 splits of the **reference images** (no content overlap between training and test).
PLCC is computed after a 4-parameter logistic mapping.

| Database | SROCC | PLCC | std (SROCC / PLCC) |
|---|---|---|---|
| LIVE | 0.983 | 0.984 | 0.003 / 0.002 |
| CSIQ | 0.977 | 0.981 | 0.003 / 0.003 |
| TID2013 | 0.963 | 0.968 | 0.007 / 0.007 |
| KADID-10k | 0.966 | 0.968 | 0.002 / 0.002 |

Cross-database, trained on all of KADID-10k and tested without retraining (SROCC / PLCC):
LIVE 0.969 / 0.955, CSIQ 0.963 / 0.963, TID2013 0.912 / 0.919.

Comparisons with published methods, ablations and per-distortion analyses are in the paper. All numbers
can be regenerated from the files in [`results/`](results) with `python code/make_tables.py`.

## Setup

```bash
git clone https://github.com/ayushcoder894/RCME-FR-IQA.git
cd RCME-FR-IQA
# install PyTorch for your CUDA version first: https://pytorch.org/get-started/
pip install -r requirements.txt
```

Pretrained weights (CLIP ViT-L/14 and ViT-B/16, DINOv2 ViT-L/14, LPIPS, PieAPP, TOPIQ-FR-PIPAL, MUSIQ,
CLIP-IQA, NLPD) are downloaded automatically by `open_clip`, `timm` and `pyiqa` on first use.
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
bash code/reproduce.sh
```

runs the whole pipeline: data download, feature extraction (GPU), intra- and cross-database experiments,
ablations, tables and figures. The steps and their outputs are listed in [`code/README.md`](code/README.md).
Feature extraction takes about 0.7 s per image pair. Training takes 3 to 9 minutes per split and database,
almost entirely on the CPU.

**Without a GPU or the datasets**, the tables and the scatter figure can be rebuilt from the shipped
results:

```bash
python code/make_tables.py      # writes paper/tables/*.tex and paper/figures/*.pdf
```

## What is in `results/`

| Path | Content |
|---|---|
| `results/exp/intra_<db>.json` | per-split test predictions, metrics and per-head scores (10 splits) |
| `results/exp/cross_kadid10k*.json` | cross-database results (full model and two feature ablations) |
| `results/exp/zeroshot_<db>.json` | training-free metrics on the whole database |
| `results/exp/ablate_feat_<db>.json` | feature-group ablation with a single CatBoost head |
| `results/exp/fusion_ablation.json` | fusion-rule and head-set ablation |
| `results/exp/preds/intra_<db>_s<i>.npz` | inner out-of-fold and test predictions of all heads for each split (input of `refuse.py`) |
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
* DISTS and the default TOPIQ-FR checkpoint were trained on KADID-10k, so we exclude them from the features.
  We use the PIPAL-trained TOPIQ-FR checkpoint instead.
* The `col` and `err` groups, the view heads and the fusion rule were designed after diagnostics on splits
  0-4 of the same protocol (`code/diag.py`, `code/cmp_cfg.py`, `code/cmp_fusion.py`). The intra-database
  numbers are therefore not an untouched test of the final design; the paper discloses this.

## Citation

A BibTeX entry will be added once the paper is published.

## License

[MIT](LICENSE) for the code. The benchmark databases have their own licences (see [Datasets](#datasets)) and are not redistributed here.
