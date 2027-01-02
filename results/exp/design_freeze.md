# Frozen design of the improved model (written 2026-12-20, before any test split was scored with it)

Intra-database model, identical for all databases:
1. The 17 tabular RCME heads, unchanged (results/exp/preds/intra_<db>_s<i>.npz).
2. One TabPFN v2 head (tabpfn 2.1.0, 8 members; 16 members of 2500 rows when there are more than 3000 training rows) on the
   scalar features. LIVE, CSIQ and TID2013 also use the group `kad` (TOPIQ-FR, DISTS, WaDIQaM-FR trained on KADID-10k).
   KADID-10k itself uses the base groups only.
3. Fusion of the 18 heads by the unchanged bagged ensemble selection on the inner out-of-fold predictions.
Command: python code/stack_net.py <db> intra tabpfn-kad --final        (KADID-10k: tabpfn-base)

Chosen with the inner folds of the training references of the ten splits only. Tried and rejected there: groups mor, vis,
transfer features from KADID-10k heads (xf), dense-block meta-features for TabPFN, 32 instead of 8 TabPFN members, both TabPFN
variants together, distortion-type recognition, and a fine-tuned TOPIQ-FR network head (no gain on CSIQ and TID2013, about +.0015
on LIVE and +.001 on KADID-10k; left out so that no image network has to be trained).

Caveat: the same ten splits were used to report the earlier model, whose test scores were known. The choices above did not use them.

Cross-database model (KADID-10k -> LIVE, CSIQ, TID2013): equal-weight mean of the standardised heads tabular RCME, TabPFN (base
groups) and TOPIQ-FR fine-tuned on KADID-10k. Equal weights were fixed in advance; no target label is used for any choice.
Command: python code/cross_net.py combine tab tabpfn net-e6-c320-f2 --final

## Second round (started 2026-12-20 02:10, after the design above had been scored)
Development again uses only inner folds of training references (intra-database) and KADID-10k folds (cross-database).
Note: at 04:02 a development script also printed the zero-shot SROCC/PLCC of one ConvNeXt network (KADID-10k fold 0) on the training
references of LIVE, CSIQ and TID2013 over ten splits, which is close to its cross-database score. The network had already been chosen by its
KADID-10k out-of-fold result (.9670 against .9618 for TOPIQ-FR); the output was removed and is not used for cross-database choices.

### Frozen design of the second round (written 2026-12-20 06:45, before any test split was scored with it)
Intra-database model = the first design plus three parts:
1. TabPFN head of LIVE, CSIQ and TID2013: additionally the score and the first 16 principal components (fitted on the context rows) of the
   embedding of each of three ConvNeXt-T full-reference networks trained on KADID-10k (`tabpfn-kad-emb3p16`). KADID-10k: unchanged (`tabpfn-base`).
2. TabICLv2 head (tabicl 2.1.0, 8 members, all training rows as context): groups base + kad (`tabicl-kad`); KADID-10k: base (`tabicl-base`).
3. Support vector regression on the same ConvNeXt embeddings (`emb-cnxt3`), not for KADID-10k.
Fusion: unchanged bagged ensemble selection over all heads.
Commands: python code/stack_net.py <db> intra tabpfn-kad-emb3p16,tabicl-kad,emb-cnxt3 --final     (kadid10k: tabpfn-base,tabicl-base)
Inner folds, first design -> this design (SROCC/PLCC, ten splits): LIVE .9824/.9837 -> .9836/.9847, CSIQ .9788/.9831 -> .9791/.9834,
TID2013 .9636/.9700 -> .9650/.9708, KADID-10k .9656/.9675 -> .9660/.9679.
Rejected on inner folds: TabICL features with embeddings, embeddings of DINOv2, per-split fine-tuning of the ConvNeXt network on LIVE (+.0001),
a joint SVR on embeddings and scalars, scores of the TOPIQ-FR networks as features, 4 or 8 instead of 16 components on TID2013.

Cross-database model: equal-weight mean of the standardised predictions of TabPFN, TabICL, and the networks TOPIQ-FR, ConvNeXt-T and DINOv2 ViT-S
(each the mean over its three KADID-10k folds). Tabular 17-head average dropped because the KADID-10k folds prefer the mean without it.
Command: python code/cross_net.py combine tabpfn tabicl net-e6-c320-f2 fr-cnxt-e6-c320 fr-dinos-e6-c320 --final
If DINOv2 folds 1 and 2 turn out much weaker than fold 0 on KADID-10k (mean below .960) it is left out.

This is the second time that the test splits are scored with a new design. The paper reports both scorings and says so.

## Fresh splits (written 2026-12-20 07:25, before any of them was computed)
The ten splits above (seeds 0 to 9) guided the design, so their scores may be optimistic. As a check, the frozen second design (80 % training,
no change of any kind) is run on ten further random splits, seeds 10 to 19, for all four databases. They are scored once and the result is
reported in the paper whatever it is. The headline numbers stay those of seeds 0 to 9. The reference images are the same, only the division
into training and test references is new, so this tests the choice of splits and not new content.
Commands: set RCME_SEED0=10 and run the same steps (run_exp.py intra, tabpfn_head.py, tabicl_head.py, emb_head.py, stack_net.py --final);
results go to results/exp/seeds10/.

## Third round (plan written 2026-12-20 16:55, before any result of it was scored on a test split)
Goal: a clearer margin on KADID-10k and better cross-database transfer. The splits 0 to 9 have been scored twice and 10 to 19 once with earlier
designs; the paper has to say that this is a third scoring. Rules: designs are chosen on inner folds of the training references (intra-database),
on KADID-10k folds and on the LIVE Multiply Distorted database (cross-database; 14 references, without the one it shares with KADID-10k).
The final design is fixed here before the test references are scored with it, once.
Motivation: the out-of-fold scores of the cross-database heads (three folds over all KADID-10k references, computed for the second round) show that
full-reference networks trained on KADID-10k itself add about .004 SROCC to the two tabular transformers (.9660 -> .9698). These folds contain
test references of the splits, so they only motivate the experiment; the design is chosen on inner folds.
1. KADID-10k: full-reference networks trained inside every split (code/fr_split.py), as further heads. This gives up the property that no image
   network is trained on the evaluated database, so the model without them stays in the paper as the main frozen-feature result.
2. Cross-database: further backbones trained on the same three KADID-10k folds.
Tried first and rejected on the inner folds of split 0: per-split fine-tuning of the KADID-10k ConvNeXt-T on TID2013 (one fold: network .9454, TabPFN head
.9677, together at best .9657) and on CSIQ (ensemble .9794 without, .9788 with it).
Choice of the KADID-10k network (one inner fold of split 0, SROCC alone / in an equal-weight mean with TabPFN and TabICL, which reach .9673 without it):
ConvNeXt-T 6 epochs .9703/.9709, ConvNeXt-T 4 epochs .9690/.9705, DINOv2 ViT-S 4 epochs .9648/.9694, ConvNeXt-S 4 epochs .9650/.9695.
Both ConvNeXt-T together .9717, ConvNeXt-T and DINOv2 (4 epochs) .9708. Chosen for all ten splits: ConvNeXt-T with 4 and with 6 epochs (2026-12-20 18:00).
Cross-database candidate queued (2026-12-20 19:14, not trained yet): ConvNeXt-T with 4 epochs on the same three KADID-10k folds (fr_nets.py cnxt 4 320).
It is added to the five-part mean only if the mean improves on the KADID-10k out-of-fold predictions and does not get worse on LIVE Multiply Distorted.
Rule for the final KADID-10k choice (written 2026-12-22 00:09, after all 60 networks were trained and before any comparison over all ten splits was run):
the network-augmented model adds to the frozen-feature heads (17 tabular heads, TabPFN-base, TabICL-base) either the 4-epoch networks, the 6-epoch networks or both,
whichever gives the highest mean inner-fold SROCC of stack_net.py (bagged selection, without --final) over the ten splits; if two differ by less than .0002, the one with
fewer networks. Only that model is then scored on the test references, once (stack_net.py --final --out=intranet_fs_kadid10k). The frozen-feature result
(intranet_kadid10k.json) stays the main result of the paper.
Ten-split inner-fold SROCC/PLCC of stack_net.py (written 2026-12-22 00:26, before the test references were scored): frozen-feature heads .9660/.9679;
+ 4-epoch networks .9688/.9706; + 6-epoch networks .9691/.9709; + both .9692/.9710. Both and the 6-epoch networks differ by less than .0002, so by the rule
above the FINAL network-augmented KADID-10k model is: 17 tabular heads + TabPFN-base + TabICL-base + the 6-epoch ConvNeXt-T networks trained inside each split
(stack_net.py kadid10k intra tabpfn-base,tabicl-base,fs-cnxt-e6-c320 --final --out=intranet_fs_kadid10k).
Result (scored once, 2026-12-22 00:33, results/exp/intranet_fs_kadid10k.json): SROCC .9713 (SD .0021), PLCC .9728 (SD .0021) over the ten test splits;
frozen-feature model .9679/.9695 on the same splits; better on 10 of 10 splits (SROCC gain +.0019 to +.0041).
Amendment (2026-12-22 00:40, while the 4-epoch cross-database ConvNeXt-T is still training and before any LIVE Multiply Distorted prediction exists): the TOPIQ-FR
checkpoints of the cross-database model were not kept, and TabPFN/TabICL have no features for LIVE Multiply Distorted. The LIVE Multiply Distorted condition is
therefore checked on the equal-weight mean of the full-reference networks whose checkpoints exist (ConvNeXt-T 6 epochs and DINOv2 ViT-S, without and with the
4-epoch ConvNeXt-T); the KADID-10k condition is checked on the five- and six-part means as planned. LIVE, CSIQ and TID2013 are not looked at before the decision.
Cross-database decision (2026-12-22 01:43, LIVE, CSIQ and TID2013 not looked at): KADID-10k out-of-fold mean, five parts .96976/.97144, six parts
(+ 4-epoch ConvNeXt-T) .96983/.97152, i.e. +.00007 SROCC (condition 1 met). LIVE Multiply Distorted, mean of the networks with checkpoints
(.work/dev/livem_check.py): ConvNeXt-T 6 epochs + DINOv2 .91645/.92317, + 4-epoch ConvNeXt-T .91161/.91966 (condition 2 not met). The candidate is
REJECTED; the cross-database model is unchanged and its targets were not scored again. (fr_nets.py saved the candidate's target predictions in
results/exp/cross_heads/fr-cnxt-e4-c320.npz; they were not evaluated.)

## Fifth stage: same-split baseline (written 2026-12-22, before any run)

Purpose: a published FR-IQA network retrained on our ten KADID-10k splits, for a paired comparison (requested by an internal review).
It is a baseline only; it is NOT added to RCME, and nothing below is selected on test references.

- Network: TOPIQ-FR (ResNet-50, IQA-PyTorch `cfanet_fr_pipal_res50`), initialised from the released PIPAL checkpoint
  (PIPAL shares no images with KADID-10k), stem and first residual stage frozen.
- Recipe: exactly the one used for the cross-database TOPIQ-FR part (net_head.py defaults): 6 epochs, 320x320 crops, batch 8,
  AdamW, one-cycle LR max 2e-5 (backbone) / 1e-4 (rest), smooth-L1 + 0.5*(1-PLCC) loss, EMA weights, mirror averaging at test.
  These settings were fixed earlier on KADID-10k folds for the cross-database model; they are not tuned again here.
- Per split: one network on all training references (`--test-only`), seed 100*s+9, scored once on the test references.
- Command: `python code/net_head.py kadid10k all pipal 6 320 --freeze=2 --test-only`
- Report: mean/SD of SROCC/PLCC over the 10 splits, plus paired tests against RCME (frozen) and RCME + split network
  (code/paired_tests.py: Nadeau-Bengio corrected t, Wilcoxon). Whatever the outcome, it is reported.

## Sixth stage: network trained on each split of TID2013 (written 2026-12-22 05:45, before any run)

Inner-fold check of fusion rules first (CPU, .work/dev/fusion_inner.py, no test reference): bagged greedy is equal to or better than
uniform, top-5, NNLS and blends on LIVE, CSIQ, TID2013 and KADID-10k (with network) inner folds (KADID-10k: bagged = NNLS .9691, uniform .9648) -> fusion rule unchanged.

Candidate: the KADID-10k variant applied unchanged to TID2013: `python code/fr_split.py tid2013 all cnxt 6 320`
(ConvNeXt-T, ImageNet init, 6 epochs, 320 crops, one network per inner fold, test = mean of 3; no setting tuned for TID2013).
Rule (inner folds only, all 10 splits, `stack_net.py tid2013 intra tabpfn-kad-emb3p16,tabicl-kad,emb-cnxt3[,fs-cnxt-e6-c320]` without --final):
adopt the network column only if the mean inner-fold SROCC rises by at least 0.0005 and PLCC does not fall. If adopted, score the
test references once with `--final --out=intranet_fs_tid2013`; otherwise the test references are not scored with it and the
attempt is reported as rejected.
- Result (2026-12-22 11:45, inner folds, 10 splits): without network SROCC .9650 / PLCC .9708; with fs-cnxt-e6-c320 .9648 / .9705
  (network alone ~.929 per fold). Rule not met -> REJECTED; TID2013 test references not scored with it.

- Correction (2026-12-22 12:30): the fifth-stage protocol above says "mirror averaging at test", but the rule was "exactly the
  net_head.py defaults", and net_head.predict scores each test image once, without its mirror image. The run used the defaults
  as stated in the command; the protocol text was wrong on this detail. The paper states that the baseline is applied once per image.

## Seventh stage: label efficiency and an untouched database (written 2026-12-22 13:00, before any run)

A. Label efficiency (analysis, all results reported, nothing selected): `code/label_scarcity.py` on all four databases, ten splits,
   10/25/50/100 % of the training references (nested, seed 1000+s, at least 3 references), 119 frozen features only.
   TabPFN v2 vs CatBoost, LightGBM, ExtraTrees, SVR, ridge (RCME settings) and their mean; scored on the unchanged test references.
B. Untouched database: VCL@FER (23 references, 575 images; never used in this work). The frozen final designs are applied without
   any change: (i) the intra-database model of LIVE/CSIQ/TID2013 (FULL heads, kad + emb from KADID-10k) on ten reference-disjoint
   80/20 splits; (ii) the cross-database model trained on KADID-10k. Reference overlap with KADID-10k is checked first
   (check_overlap.py); overlapping references would be removed. Scored once; reported whatever the outcome.
- 2026-12-22 14:50 VCL@FER overlap (check_overlap.py vclfer): 0/23 shared with KADID-10k (max 15 inliers), LIVE (10), CSIQ (22); TID2013 1 at threshold (IMG_09 vs I18, 25 inliers) = visually different scenes (bridge vs portrait), spurious. No reference removed.

## Notes added 2026-12-22 19:51 (the entries above are left as they were)

- Seventh stage, results (each scored once, 2026-12-22 afternoon/evening). VCL@FER has 23 references and 552 distorted images
  (the "575" above counts the 23 references as well).
  B(i) intra-database, frozen design of LIVE/CSIQ/TID2013 (`stack_net.py vclfer intra tabpfn-kad-emb3p16,tabicl-kad,emb-cnxt3 --final`):
  mean SROCC/PLCC over ten splits 0.9763/0.9758 (SD 0.0042/0.0047); 17 conventional heads alone 0.9743/0.9741.
  B(ii) cross-database model trained on KADID-10k (`cross_extra.py vclfer combine`): SROCC/PLCC 0.9362/0.9270. Its parts: ConvNeXt-T
  0.9421, TabPFN 0.9325, DINOv2 ViT-S 0.9316, TabICL 0.9297, TOPIQ-FR 0.9283 (retrained, because the checkpoints of the cross-database
  model had not been kept; KADID-10k out-of-fold 0.9623 against 0.9625 before). UNFAVOURABLE: the training-free HaarPSI alone reaches
  0.9465 on VCL@FER, and the ConvNeXt-T part alone is above the five-part mean. Reported as it is; the design is not changed.
  A. label efficiency: `results/exp/label_scarcity.json`, all 40 split keys.
- Time stamps in this file were typed by hand. The git history confirms "plan before result" only for the fifth and sixth stages;
  the plans of stages two to four entered git together with their results, and the seventh stage was written before its runs but
  committed after them. This file is a dated working record, not a formal pre-registration.
- Names: from the eighth stage on, "FF-TabPFN" = TabPFN on the 119 frozen features (files `*_tabpfn-base_*`), "RCME" = 19 heads on the
  same features (no KADID-10k-trained features), "RCME-Aux" = the model called RCME above for LIVE/CSIQ/TID2013/VCL@FER (kad + emb),
  "RCME-Net" = the KADID-10k variant with a network trained in each split, "RCME-X" = the cross-database model.

## Eighth stage: evidence for a simpler main model, baselines and controls (written 2026-12-22 19:51, before any run of it)

Background. An internal audit of draft v18 (2026-12-22) found that TabPFN alone on the 119 frozen features is within about 0.002 SROCC
of the full ensemble. From v19 on, this simplest configuration (FF-TabPFN) is the MAIN model of the paper and the ensembles are
reported as steps above it. This choice was made after all test scores above were known; FF-TabPFN scores below RCME, RCME-Aux and
RCME-Net on all four databases (0.9843/0.9745/0.9641/0.9672 SROCC on LIVE/CSIQ/TID2013/KADID-10k), so the choice lowers the headline.
It must be disclosed in the paper. No model is changed by anything below.

Rules for every run of this stage
1. No existing result file is overwritten; new scripts write new files.
2. FF-TabPFN and all variants stay as defined. The runs are baselines, controls, ablations and tests on new data. No row becomes a
   model because of its test score; settings of baselines are fixed here or chosen on inner folds of training references only.
3. A test set is scored once per listed model; every row is reported, also unfavourable ones; an unfinished run is reported as unfinished.
4. Statistics: per-split paired differences over the ten splits, Nadeau-Bengio corrected resampled t-test (ratio n_test/n_train),
   95 % interval from the same corrected standard error, Holm correction within the families named below, Wilcoxon as a description
   only. "Better" is written only for Holm-corrected p < 0.05. Cross-database: 10,000 bootstrap resamples of reference images (seed 0).
   PRIMARY comparison of the paper: FF-TabPFN against TOPIQ-FR fine-tuned on the same splits (E9; KADID-10k exists).
5. One GPU job at a time; all runs resume.

E1 Statistics from saved predictions (CPU, `code/paired_all.py`, read-only on old files). (a) per-split SROCC/PLCC/KROCC/RMSE of
   FF-TabPFN, TabICL on the same features and their plain mean (the mean is post hoc, descriptive); (b) per-split values of every row
   of the fusion ablation (same weights as refuse.py; means must reproduce fusion_ablation.json); (c) paired tests, families:
   F1 FF-TabPFN against CatBoost, LightGBM, ExtraTrees, SVR, ridge and their mean on the same 119 features (label_scarcity.json, 100 %),
   four databases; F2 steps: RCME - FF-TabPFN, 17 conventional heads - FF-TabPFN, RCME-Aux - RCME, RCME-Net - RCME; F3 KADID-10k:
   FF-TabPFN, RCME, RCME-Net, ConvNeXt-T networks, TOPIQ-FR, pairwise; (d) training-free metrics on the same test splits (HaarPSI,
   VSI, and the single feature with the highest |SROCC| on the training references of each split); (e) bootstrap intervals for
   RCME-X, its five parts, HaarPSI and VSI on LIVE, CSIQ, TID2013 and VCL@FER, and for the differences to RCME-X.
E2 FF-TabPFN on data it has not been scored on (GPU about 1.5 h; existing scripts, BASE = pix+dfr+nr+clip+dino+col+err):
   `tabpfn_head.py` and `tabicl_head.py` with BASE on (a) vclfer, ten splits; (b) live, csiq, tid2013 with RCME_SEED0=10 (ten further
   splits); (c) live, csiq, tid2013 with --train60. Then, CPU: RCME (19 heads) on the same sets with
   `stack_net.py <db> <tab> tabpfn-base[-t60],tabicl-base[-t60] --final --out=intranet_base[60]_<db>` (also seeds 0-9 of LIVE, CSIQ,
   TID2013, which so far exist only as an ablation row). FF-TabPFN = the test predictions of tabpfn-base, scored once by E1.
E3 Feature-group ablation with FF-TabPFN (GPU about 5 h, `code/abl_tabpfn.py`): live, csiq, tid2013, kadid10k, vclfer; ten splits;
   settings of tabpfn_head.fit_predict, all training rows as context, seed = split, no inner folds. Fixed list of group sets:
   pix; pix+dfr; pix+col+err; pix+dfr+col+err; clip+dino; pix+dfr+nr+clip+dino (challenge groups); all-dfr; all-nr;
   all-dfr-nr (no feature from a model trained on human quality or similarity judgements; CLIP-IQA goes with its group);
   all-clip; all-dino; all-clip-dino; all-col; all-err; all (= existing tabpfn-base, not re-run). Report every row with its paired
   difference to "all" (Holm per database). "all" stays the input of the main model whatever comes out. On VCL@FER the rows with
   and without col/err are the only test of these groups that is free of the TID2013 error analysis.
E4 Metric-fusion and frozen-activation baselines on our splits (CPU, `code/fusion_baselines.py`): four databases + vclfer, ten splits.
   Inputs: (a) the 14 pix scores; (b) pix+dfr (18 scores). Fusers: non-negative linear regression on scores oriented by their sign on
   the training rows; ridge; RBF-SVR (the regressor of multi-method fusion). (c) PCA (95 % variance, at most 256 components, fitted on
   training rows) + RBF-SVR on the VGG statistics block vgg_s and on the CLIP ViT-L/14 difference block. Settings by 0.6 SROCC + 0.4 PLCC
   on the three inner folds of each split: SVR C in {1, 5, 20, 100}, gamma in {0.25, 1, 4} x scale, epsilon 0.05; ridge alpha in
   {1, 10, 100, 1000}. Standardisation on training rows. They are baselines "in the style of" MMF and ActMapFeat/CONTRIQUE-FR, not
   reproductions. Paired differences to FF-TabPFN on the same inputs (E3) and on all features.
E5 Equal-input comparison (CPU + little GPU, `code/equal_input.py`): live, csiq, tid2013. Inputs (i) 119 features, (ii) + kad,
   (iii) + kad + emb (per network 16 principal components fitted on the fitting rows, and its score). Regressors with RCME settings,
   no meta-features: TabPFN, TabICL, CatBoost, LightGBM, ExtraTrees, SVR, ridge, mean of the five conventional ones. Existing
   predictions are reused (TabPFN i-iii, TabICL i-ii). Report input x regressor; statements about the tabular transformers quote only
   differences within one input set.
E6 Tuned conventional regressors (CPU about 15 h, `code/tuned_heads.py`): 119 features; CatBoost, LightGBM, ExtraTrees, SVR; random
   search with RandomState(7000+s), 30 configurations (15 on KADID-10k), configuration 0 = the RCME setting; selection by
   0.6 SROCC + 0.4 PLCC on the three inner folds; refit on all training rows; test scored once. Spaces: CatBoost iterations
   {300, 600, 1200}, depth 4-8, learning rate log-uniform 0.02-0.15, l2 1-20; LightGBM trees {300, 600, 1200}, leaves {7, 15, 31, 63},
   learning rate log-uniform 0.01-0.1, column share 0.3-1, minimum leaf {5, 20, 50}; ExtraTrees 300 trees, depth {8, 12, 20, none},
   features {sqrt, 0.3, 0.6, 1.0}, minimum leaf {1, 2, 5}; SVR C log-uniform 0.5-200, gamma scale x log-uniform 0.05-5, epsilon
   {0.02, 0.05, 0.1}. FF-TabPFN stays untuned. If one KADID-10k split needs more than 1.2 h, 8 configurations there (decided on time alone).
E7 Controls (`code/controls.py`, log kept in results/logs): (i) kadid10k split 0 and tid2013 split 0: test labels replaced by NaN
   before anything is fitted; FF-TabPFN, TabICL and the 17 conventional heads are refitted and compared with the stored predictions;
   (ii) training labels permuted (seed 0) on the same two splits: test |SROCC| expected near 0; (iii) batch independence of FF-TabPFN on
   live split 0 and tid2013 split 0: test rows predicted together, one by one and in shuffled order, largest absolute difference;
   (iv) nested selection: the choice among the recorded designs repeated with the inner folds of each split only.
E8 CLIP activation, sensitivity only (GPU about 3 h). The OpenAI CLIP weights were run with GELU instead of QuickGELU (features.py
   loads ViT-L-14 / ViT-B-16 'openai' without force_quick_gelu). `code/extract_clipq.py` re-extracts the clip group (11 scalars, image
   and text embeddings) with force_quick_gelu=True for the five databases into new files; FF-TabPFN and TabICL are fitted on the 119
   features with these columns replaced (final fits, splits 0-9). Both variants are reported whatever the change. The as-run features
   stay those of every model. If a database mean moves by more than 0.002 SROCC, this is said in the main text and the authors decide in
   writing, before any further run, whether the pipeline is repeated.
E9 Same-split TOPIQ-FR on TID2013, CSIQ and LIVE (GPU up to about 15 h for a; baseline only, never part of a model).
   (a) PRIMARY: initialised from the PIPAL checkpoint, stem and first stage frozen, 320 crops, batch 8, all other settings the
   net_head.py defaults = the KADID-10k baseline of the fifth stage. Epochs: tid2013 6 or 20; csiq and live 20 or 60, chosen per
   database by the mean SROCC over the three inner folds of split 0 (`--inner-only`); a difference below 0.0005 -> the larger number.
   This choice can only favour the baseline (training references of split 0 are test references of other splits). Then one network
   per split on all training references (`--test-only`, seed 100*s+9), applied once per image, scored once.
   (b) the same with the released KADID-10k checkpoint as initialisation and the epochs chosen in (a), for tid2013 first, then csiq and
   live if time allows (decided by time alone); it is compared with RCME-Aux, which also uses KADID-10k labels.
   Order: tid2013, csiq, live. Paired tests FF-TabPFN - (a) and RCME-Aux - (b), Holm over the databases. The retrained values are
   printed next to the published TOPIQ-FR values as a check of the retraining.
E10 Matched TOPIQ-FR on KADID-10k (GPU about 10 h, `code/topiq_split.py`): per split three TOPIQ-FR networks, one on each pair of the
   three inner folds (as fr_split.py), settings of the fifth stage, seeds 1000+100*s+f; test prediction = mean of the three networks,
   each averaged over the image and its mirror image. Stored: each network's test predictions with and without mirror. Reported:
   single network (fifth stage), three without mirror, three with mirror; paired tests against FF-TabPFN, the ConvNeXt-T networks and
   RCME-Net.
E11 Label efficiency against a fine-tuned network (GPU about 7 h, `code/label_scarcity_net.py`): kadid10k, ten splits, the reference
   subsets of label_scarcity.py (10, 25, 50 %); TOPIQ-FR from PIPAL, freeze 2, 320 crops, exactly 3,000 steps for every subset, seed
   100*s+9, applied once per image; 100 % = the fifth-stage baseline. No selection.
E12 PIPAL: not started. It needs the owner's approval of a 5.84 GB download; its protocol will be written here before the data are opened.
E13 Measured cost (`code/cost.py`, machine otherwise idle): 20 fixed pairs of KADID-10k and of LIVE, warm-up 5 pairs, median of 3 runs;
   seconds per pair for every feature group, fitting time, prediction time for 1 and for 155 pairs, peak GPU memory, for FF-TabPFN,
   RCME, RCME-Aux, RCME-Net, one TOPIQ-FR and the ConvNeXt-T networks.
E14 FF-TabPFN + networks trained in the split, KADID-10k (CPU): mean with weights 1/2 of tabpfn-base and fs-cnxt-e6-c320, each
   standardised with the mean and SD of its inner out-of-fold predictions; scored once. It counts as one more model scored on the
   KADID-10k test references (so far: RCME after stages 1, 2 and 3, RCME-Net, and the baselines TOPIQ-FR and ConvNeXt-T alone).
E15 KROCC and RMSE for the main rows (in E1).

Order of the GPU runs: E2, E7, E3 (small databases, then kadid10k), E9a tid2013, E8, E9a csiq and live, E10, E9b, E11, E13 at a
quiet moment. If time runs out, cut in this order: E11, E9b for csiq and live, E10. E1-E4 and E9a are never cut.

### Additions to the eighth stage (written 2026-12-22 20:06; the text above is unchanged, its SHA-256 at 19:51 is kept in the working notes)

Order of the GPU runs, changed for a practical reason only: E9a for tid2013 is queued directly after E2, before E7 and E3, because
the scripts of E3 and E7 were still being written and reviewed when the GPU became free. No result of the eighth stage was known
when this was decided (E2 was running; none of its test predictions had been scored).

E16 Descriptive analyses of the main model (CPU, from saved predictions; nothing is selected, every number is reported):
   (a) SROCC within each distortion type for FF-TabPFN on every database that has type labels: the test predictions of the ten
   splits are averaged per image (as in the per-type table of the earlier stages) and Spearman's coefficient is computed per type;
   on TID2013 and KADID-10k also for the E3 sets "pix+dfr+nr+clip+dino" (the five challenge groups) and "all-col", "all-err", so that
   the effect of the col and err groups per type is measured with the main regressor instead of the CatBoost head.
   (b) Residuals of FF-TabPFN on training references (inner out-of-fold predictions only, as code/residuals.py): share of the
   residual variance explained by the mean residual per reference and per distortion type (R^2 and adjusted R^2), for the five
   databases; correlation of the mean residual per reference with that of the TOPIQ-FR network trained on KADID-10k only, for the
   databases other than KADID-10k.

E17 Second target outside the development set: LIVE Multiply Distorted (written 2026-12-22 20:12, before any feature of this database is
   extracted; GPU about 2.5 h, of which about 2 h for retraining the three TOPIQ-FR fold networks of the cross-database model, whose
   checkpoints are not kept by cross_extra.py). Reason: the statement on transfer rests on VCL@FER alone (23 references, four types).
   Data: as loaded by datasets.livem(): 14 references (the 15th, "wheel", is in KADID-10k and is left out), 420 distorted images, two
   parts from two separate rating sessions (blur followed by JPEG; blur followed by noise), DMOS.
   Earlier use, to be disclosed: sixth stage, the mean of the network parts with saved checkpoints was scored on it once to decide on a
   candidate network (rejected; ConvNeXt-T + DINOv2 0.9164/0.9232 pooled). It is therefore not untouched. No feature of the
   descriptor and no tabular model has been computed on it.
   (a) Transfer, primary: same pipeline as for VCL@FER, unchanged (extract.py, extract_extra.py, extract_err.py 4, extract_more.py,
   apply_nets.py livem cnxt-e6-c320,dinos-e6-c320; cross_extra.py livem tabpfn | tabicl | net | combine). Reported: RCME-X, its five
   parts (the TabPFN part is FF-TabPFN fitted on all of KADID-10k), HaarPSI, VSI and the best single feature; SROCC/PLCC pooled over
   the 420 images (as in the sixth stage) and for each of the two parts separately; bootstrap over the 14 references as in E1(e).
   Scored once, reported whatever the outcome; no model is changed.
   (b) Within the database, secondary and noisy (three test references per split): FF-TabPFN and TabICL on the 119 features, ten
   reference-disjoint 80/20 splits, existing scripts and settings.
   Place in the GPU order: after E9a for tid2013 and the small databases of E3.

Correction (2026-12-22 20:33): the background paragraph of the eighth stage says that FF-TabPFN scores below RCME, RCME-Aux and RCME-Net on all
four databases. This is true for the models that were the main results before (RCME-Aux on LIVE, CSIQ and TID2013; RCME and RCME-Net
on KADID-10k), but not for RCME (19 heads, no KADID-10k features) on LIVE: 0.9837 against 0.9843 for FF-TabPFN.

E12 PIPAL as a transfer target (protocol written 2026-12-22 20:39; the download was approved by the owner today and is running; the archive has
not been opened, no PIPAL image or score has been read, and no PIPAL result exists).
- Data: the public training part of PIPAL from `pipal.tar` (IQA-PyTorch collection): expected 200 references and 23,200 distorted
  images of 288 x 288 with Elo-based scores. Counts and the direction of the scores are confirmed on arrival from the files and
  documentation only. It is not the official test set (its scores are not public); the paper says so. PIPAL was not used at any
  earlier point of this work; two parts of our models have seen it through released weights, see the exclusion below.
- Overlap: `check_overlap.py pipal` against KADID-10k before anything is scored; references shared with KADID-10k are removed and
  their number is reported.
- Fixed exclusion: everything that has seen PIPAL ratings. That is the feature TOPIQ-FR (PIPAL weights) in group dfr, and the
  TOPIQ-FR network part (initialised from the PIPAL checkpoint). 118 features remain.
- Models, fixed now, fitted on KADID-10k only, no PIPAL score used except for the logistic mapping of PLCC:
  (a) PRIMARY: FF-TabPFN on the 118 features (full KADID-10k as context);
  (b) TabICL on the same 118 features;
  (c) the two ConvNeXt-T and DINOv2-S networks trained on KADID-10k (existing checkpoints, as for VCL@FER);
  (d) RCME-X without the PIPAL parts: equal-weight mean of (a), (b) and the two network parts of (c), each standardised with its
      KADID-10k out-of-fold statistics.
- Comparison on the same images: HaarPSI and VSI (no ratings), every single feature of the 118 (reported as a list, the best one
  named), LPIPS, DISTS, PieAPP and the released TOPIQ-FR trained on KADID-10k where their weights are on disk. Models trained on
  PIPAL (TOPIQ-FR-PIPAL, AHIQ) are shown only as marked upper references, not as comparisons. Published KADID-10k -> PIPAL values are
  cited as context only, with their test set named.
- Report: pooled SROCC, PLCC, KROCC; bootstrap over reference images (10,000 resamples, seed 0) with paired differences of (a) and (d)
  to HaarPSI and to the best part; SROCC per distortion family if the files of the archive give the family of each image.
- Subsampling rule, fixed before any score: time the feature extraction on the first 250 pairs. If the rate is above 1.1 s per pair,
  use the first 100 references of `RandomState(0).permutation(sorted(references))`.
- Expectation written before the run: SROCC between 0.6 and 0.75, possibly below a single released metric. Whatever the outcome, it is
  reported in the transfer table and discussed as a limit. Scored once.
- Place in the queue: after E17 and E3 kadid10k.

## Additions after the second internal review (2026-12-22 21:09)

State when this was written: E7 had produced its first lines. The permutation control of FF-TabPFN (one permutation, seed 0, split 0)
gave a test SROCC of 0.637 on TID2013 and -0.062 on KADID-10k; in both runs the predictions were nearly constant (SD 0.006 in units
of the SD of the scores). The removal of test scores changed predictions by at most 0.005 SD (GPU non-determinism), and repeated
prediction was identical. E3 was running; E9a, E4 (TID2013, KADID-10k), E5, E6, E8, E10-E13 and E17 had no result. The experiments
below were proposed by an internal review of the first complete draft. None of them changes a model; every listed row is reported.

E18 Permutation null distribution (extends E7 (ii); made because of the 0.637 above, which stays in the paper). FF-TabPFN, split 0:
100 permutations on TID2013 (RandomState(0)...RandomState(99); seed 0 is the run already made) and 25 on KADID-10k (seeds 0-24).
Report for the test SROCC: signed mean, SD, range, share of |SROCC| > 0.3; the SD of the predictions; and the Spearman correlation
between the test SROCC and the (chance) correlation of the permuted with the true training scores. Reading fixed now: no leak is
indicated if the signed mean lies within three standard errors of zero. If it does not, the cause is investigated before submission
and reported.

E19 FF-TabPFN without the TOPIQ-FR feature (118 features; dfr_topiq_pipal removed, nothing else changed): five databases, ten splits.
Reason: the fine-tuned TOPIQ-FR baseline starts from the checkpoint that produces this feature. Report the paired difference to
FF-TabPFN and, on the databases with a same-split TOPIQ-FR baseline, to that baseline (descriptive, next to the primary comparison).

E20 Transfer with other regressors and feature sets (explains where transfer fails; targets were scored before, so all rows are
reported and none becomes a model): fitted on all of KADID-10k, applied to LIVE, CSIQ, TID2013, VCL@FER (and LIVE Multiply Distorted
once E17 is scored): CatBoost, ExtraTrees and the mean of five conventional regressors with the fixed settings of label_scarcity.py on
the 119 features; TabPFN on the sets pix, pix+dfr and pix+dfr+nr+clip+dino. SROCC, PLCC, bootstrap over references as in E1 (e).

E21 Few ratings of the target (VCL@FER; its scores were used before only for the single scorings of the seventh and eighth stage).
For draw s = 0..9: p = RandomState(s).permutation(sorted references); the last 5 references are the test set, the first k of the
other 18 are rated, k in {0, 1, 2, 3, 5, 9, 18}. Models, all on the 119 features with the settings of FF-TabPFN:
(a) TabPFN with the rows of the k rated references as context (k >= 1);
(b) TabPFN with all KADID-10k rows plus the rows of the k rated references as context. Scores are standardised per database (KADID-10k
    with its own mean and SD; the target rows with the mean and SD of the k rated references; for k = 0 only KADID-10k rows are
    used). Above 3,000 rows the rule of tabpfn_head.py applies (16 members of 2,500 rows); the target rows are part of every member;
(c) ExtraTrees with fixed settings and (d) the support vector regression on the 18 pix and dfr scores (settings by inner folds over
    the rated references when k >= 3, else the default of E4's grid centre), both on the rated target rows only;
(e) HaarPSI on the same test rows.
Report mean SROCC and PLCC over the ten draws per k with the SD, and the smallest k at which (a) and (b) exceed HaarPSI in the mean.
No test rating is used for fitting or scaling. Scored once.

Post hoc summaries from stored per-split scores (no new fits, labelled post hoc in the paper): averages over the four databases of the
paired differences of E1; the smallest equivalence margin delta for which the 90 % corrected interval of FF-TabPFN minus TOPIQ-FR lies
inside (-delta, +delta); paired differences on the ten further splits.

Not done, although proposed: scoring the ConvNeXt-T split networks on TID2013 (the earlier written decision not to score them stays),
AutoGluon, a newer TabPFN version, five-fold cross-fitting.

Wording rule for the primary comparison E9 (written 2026-12-22 21:10; the KADID-10k result is known: FF-TabPFN minus TOPIQ-FR +0.0015 SROCC,
not resolved; no test score of the baseline on TID2013, CSIQ or LIVE exists). The value 0.005 is a wording rule chosen after the
KADID-10k result was seen, not a pre-specified equivalence margin; the tables give the smallest margin instead.
- No database with a resolved difference (Holm over the four databases) and no mean of FF-TabPFN more than 0.005 SROCC lower:
  "no difference to a fine-tuned TOPIQ-FR is resolved on identical splits of four databases", with the range of the differences.
- A mean 0.005 or more lower on one database, or one resolved loss: "comes within x of a fine-tuned TOPIQ-FR on y databases and is
  lower on z"; the wording "most of the training" may stay.
- Resolved losses on two or more databases: the result is stated as a cost of x SROCC, and "most of the training can be replaced"
  is removed from title-level statements, abstract and conclusions.
E6: the paired differences of each tuned regressor to FF-TabPFN form one Holm family per metric (four regressors x four databases;
fewer if a regressor is reported as unfinished). If a tuned tree ensemble reaches the four-database mean SROCC of FF-TabPFN, the
title is changed to one that does not stress the in-context model.

Notes (2026-12-22 21:43), before the runs of E12 and E18-E21:
- E21, deviation from "scored once": while the script was written, a first test run fitted models (c) ExtraTrees and (d) the support
  vector regression on real VCL@FER ratings and displayed their scores and those of HaarPSI (e). Models (a) and (b), the subject of
  E21, were not fitted or scored. The script was then changed so that test runs use synthetic scores. Nothing in the script or the
  protocol was changed after these scores were seen. The paper states that (c), (d) and (e) were seen once before the final run.
- E21 (d), "default of E4's grid centre" for k < 3: read as C = 5 and gamma = 1 x scale (the C grid has four values, so there is no
  unique centre); fixed in the script before any score of (d) at k = 1 or 2 was used for anything.
- E12, points the protocol left open, fixed now before any PIPAL score is computed: (1) references shared with KADID-10k are removed
  first, the subsampling rule is applied to the rest; (2) "best part" for the paired difference of FF-TabPFN means the best of the
  other three parts on PIPAL (chosen on PIPAL scores, so optimistic for that part); (3) the distortion family of an image is inferred
  from the file-name code and the group sizes in the dataset documentation, and the paper says "inferred"; (4) AHIQ is not computed
  (about 13 h of GPU time); the released TOPIQ-FR trained on PIPAL is the only marked upper reference.
- E7 (iv), nested selection: the first run stopped after four LIVE splits with a file-access error on Windows (no result was
  reported from it); it is run again with a retry on the file write. Finished units are kept.
- Feature extraction scripts now pause when the GPU is above 83 degrees C (no effect on values).

E18 result and investigation (2026-12-23 01:29). Result: the mean test SROCC under permuted training scores is not within three standard errors
of zero: TID2013 +0.120 (SD 0.343, SE 0.034, 100 permutations, 67 positive), KADID-10k +0.233 (SD 0.323, SE 0.065, 25 permutations,
18 positive). Predictions are nearly constant (mean SD 0.012 and 0.008 of the SD of the scores; R^2 0.002 and 0.004). The test SROCC
follows the chance correlation between permuted and true training scores (r = 0.76 and 0.77), with a positive intercept (0.115 and
0.219). As the protocol requires, the cause is investigated before anything is concluded. No test score enters the fit (they are NaN
in the fitting code, checked by E7 (i)), so the working hypothesis is a property of the model under uninformative labels (for
example a dependence of the nearly constant prediction on the position of a row in feature space combined with the skew of the
scores), not a leak. Checks, fixed now, FF-TabPFN on TID2013 split 0 unless stated, 30 seeds each, all outcomes reported:
(a) training scores replaced by independent Gaussian noise (no relation to any image): if the positive mean stays, it cannot come from
    the scores;
(b) permuted training scores with reversed sign: a leak of true scores would keep the sign of the test correlation with the true
    scores, a property of the model under skewed labels would reverse it;
(c) permuted scores after a rank-Gaussian transform (no skew);
(d) the same 100 permutations with ridge regression and ExtraTrees on the 119 features (CPU), which have no pre-training;
(e) Spearman correlation of the permuted-label predictions with the distance of a test row to the training rows in feature space.

### 2026-12-23 14:20 — E18 investigation: outcome of checks (a)–(e)

All five checks were fixed in the entry of 01:35 before they were run. TID2013, split 0. Results (`results/exp/stage8/perm_null_check.json`):

| Check | n | Mean test SROCC | SE | Positive |
|---|---|---|---|---|
| E18 itself: permuted ratings, TabPFN | 100 | +0.120 | 0.034 | 67 |
| (a) Gaussian noise as ratings, TabPFN | 30 | +0.128 | 0.061 | 19 |
| (b) permuted ratings with reversed sign, TabPFN | 30 | +0.136 | 0.073 | 20 |
| (c) permuted ratings, rank-Gaussian transformed, TabPFN | 30 | +0.167 | 0.074 | 21 |
| (d) permuted ratings, ridge | 100 | −0.006 | 0.014 | 53 |
| (d) permuted ratings, ExtraTrees | 100 | +0.023 | 0.013 | 57 |

(e) Stored E18 predictions against the mean distance to the 10 nearest training rows: mean Spearman −0.204 (SE 0.029, 26 of 100 positive); mean prediction over permutations against distance −0.648; distance against true rating −0.579; mean prediction against true rating +0.417.

Reading, written after the results. The positive mean does not depend on the content of the training ratings: it is the same size with pure noise and, decisive for the leak question, with reversed ratings. Information from test ratings that reached the model would change sign under (b); it does not. Ridge shows no shift and ExtraTrees a small one. With uninformative ratings TabPFN predicts slightly lower values (SD of predictions about 0.012 against a rating SD near 1.2) for rows far from the training rows, and on TID2013 such rows are the strongly distorted images. The shift is therefore a property of this regressor under uninformative ratings, not a path from test ratings to predictions. The pre-fixed limit of E18 (mean within 3 SE of zero) was not met and is reported as not met. Limits of this investigation: one database and one split for (a)–(c), 30 repetitions each, none of the three means alone is beyond 3 SE; the distance explanation in (e) is a correlation and was formed after seeing E18. Nothing else in the paper is changed by this.

### 2026-12-23 14:45 — Correction to the entry of 14:20 (reading of check (b) of the E18 investigation)

The entry of 14:20 misread check (b). The plan (entry of 2026-12-23 01:29, not "01:35" as the entry of 14:20 wrote) fixed the reading before the run: "a leak of true scores would keep the sign of the test correlation with the true scores, a property of the model under skewed labels would reverse it". The sign was kept (+0.136). The sentence "Information from test ratings that reached the model would change sign under (b); it does not", and the words "decisive for the leak question", are therefore wrong and are withdrawn. The numbers of the entry of 14:20 are unchanged.

Corrected reading.
- Check (b), read as fixed in advance, does not speak against a leak. It speaks against the skew of the scores as the cause, and check (c) agrees (the shift stays after the rank-Gaussian transform). The skew part of the working hypothesis of 01:29 is not supported.
- That no test score reaches the fit rests on other grounds, which do not depend on (b): the fitting code receives training rows only; deleting the test scores from the files changes the predictions by no more than a plain refit does (E7 (i)); and with independent noise in place of the training scores (check (a)) the fit holds no information about quality at all, yet the shift stays, so it is carried by the feature values of the rows and by the pre-trained model, not by any score.
- Ridge on the same rows shows no shift, ExtraTrees a small one (check (d)); check (e) links the nearly constant predictions to the distance of a row from the training rows. The reading "a property of TabPFN under uninformative scores" stays, as a hypothesis supported by these observations, not as a proven mechanism. Why the pre-trained model gives numerically lower values to distant rows is not known.
- The values r = 0.76 and 0.77 in the entry of 01:29 for the relation between test SROCC and chance training correlation: the stored values (`corr_with_train_corr` in `perm_null.json`) are 0.760 for TID2013 and 0.754 for KADID-10k; 0.77 was a different coefficient computed by hand. The paper uses the stored values.

The error was found by an independent check of the paper text against this record on 2026-12-23.

### 2026-12-23 15:18 — New line of work (v20): ratings that are relative to the pool of one reference. Exploration so far, roles of the data, and the checks E22a and E22b, fixed before any test score

**Why this entry.** On 2026-12-23 the goal of the project changed: the paper shall carry a new model as its main part, and the study of versions 1 to 19 becomes its analysis part. Everything below was written before any test split, any transfer target or any PIPAL validation image was scored for this line of work. The time in the heading comes from the system clock.

**Term.** The *pool* of a reference image is the set of its distorted versions in one database. *Pair mode*: a model scores each (reference, distorted) pair alone, as all models in versions 1 to 19 do. *Pool mode*: the score of an image is changed by a statistic of the scores of the other images of the same pool (no rating is used).

**Observation on training-side data only** (scripts `code/explore/pool_explore1.py` to `pool_explore5.py`; they read ratings of training references and of the PIPAL training set only).
1. Ratio of the SD of the per-reference mean rating to the SD of all ratings: TID2013 0.004 (the 20 training references of split 0), PIPAL training set 0.029 (198 references), KADID-10k 0.120, LIVE 0.138, CSIQ 0.183, VCL@FER 0.146 (training references of split 0 each). In TID2013 and PIPAL the mean rating of a pool carries no information. Both databases built their ratings from comparisons among the distorted versions of one reference (Swiss system; Elo).
2. Stored inner-fold predictions of the ten outer splits (training references only), pooled SROCC before and after subtracting the pool mean of the predictions: TID2013 .9593 to .9635 for FF-TabPFN (10 of 10 splits higher) and .9385 to .9563 for the ConvNeXt-T networks (10 of 10); KADID-10k .9648 to .9635 (0 of 10); CSIQ .9750 to .9574; LIVE .9805 to .9753; VCL@FER .9700 to .9660.
3. PIPAL training set, single features, no fit: pooled SROCC before and after subtracting the pool mean: MDSI .586 to .708, VSI .540 to .678, FSIM .591 to .684, LPIPS-Alex .587 to .684, SSIM .516 to .608, HaarPSI .589 to .638, PieAPP .706 to .738. Mean change of the 20 best features: +.057 (pool mean subtracted), +.062 (pool z-score).
4. PIPAL training set, five folds over references, 57 frozen features (without the PIPAL-trained TOPIQ-FR score), pooled SROCC on held-out references: ridge .776; with the pool mean of its predictions subtracted .789; fitted on pool z-scored features .797. ExtraTrees .784; .804; .816; raw and z-scored features together .817.
5. Ridge fitted on the PIPAL training set and applied to KADID-10k in pair mode: fitted on all rows as usual, against fitted on differences inside pools only (features and ratings minus their pool means; the "within" fit). All 57 features: .895 against .900 (ridge strength 1) and .884 against .904 (strength 1000). The 11 classical metrics alone: .738 against .896.
6. A sixth script (ExtraTrees with pool-relative copies of the features on the inner folds of TID2013, CSIQ, LIVE, KADID-10k) was still running when this entry was written. Its result will be added in the next entry whatever it is.

Literature (two reading reports of today, `.work/audit/v21/`): that TID2013 scores cannot be compared between contents is published (Mikhailiuk et al. 2018; UPIQ); for PIPAL it is stated in weaker form. Not found: the constant pool mean as a number, its effect on pooled correlations, or a correction of predicted scores inside a pool. These are search results, not proof of absence.

**Roles of the data from now on (new model).**
- Development data: the inner folds of the ten outer splits of LIVE, CSIQ, TID2013, KADID-10k and VCL@FER; the PIPAL training set (198 references; folds over references); and, for models trained on PIPAL only, KADID-10k as a development target in pair mode (point 5 already used it so).
- Not to be scored for the new model until its protocol is written here: the test parts of the ten outer splits; LIVE, CSIQ, TID2013, VCL@FER and LIVE Multiply Distorted as targets of models trained on PIPAL; all targets of new models trained on KADID-10k; the 1,000 PIPAL validation images (`Val_Dist`, `val_label.txt`), with the single exception E22a below.
- Which database is pool-relative is fixed by its published rating procedure, not by target ratings: TID2013 and PIPAL are pool-relative; LIVE, CSIQ, KADID-10k, VCL@FER and LIVE Multiply Distorted are not. Where training ratings exist, the ratio of point 1 must agree (below 0.05 for pool-relative), computed on training references only.

**E22a — PIPAL validation file: which version, and are its ratings pool-relative? (ratings, PSNR and SSIM only)**
- Data: the 1,000 images of `Val_Dist`, their 25 references, `val_label.txt`. Only two metrics are computed: PSNR and SSIM, with the code of the feature group pix (`piq.psnr` on RGB, scikit-image SSIM on grey levels).
- (1) Version. Pooled SROCC of PSNR and of SSIM in pair mode. Published values: validation of NTIRE 2021 PSNR .255 and SSIM .340; validation of NTIRE 2022 PSNR .234 and SSIM .319. The version with the smaller sum of the two absolute differences is taken. If the two sums differ by less than .010, the version is called undecided and both published bars are named in the paper.
- (2) Ratings only: number of images per reference, and the ratio of point 1 on the validation ratings. Reading fixed now: below 0.05 the ratings are pool-relative among the released images; otherwise the released images are part of a larger rated pool that we do not have (the reports say the new images were added to the existing Elo scores), and pool mode over the released images is not the matching correction.
- (3) Pool mode for the two metrics: pooled SROCC after subtracting the pool mean (main form) and after the pool z-score. Prediction written now: if the ratio in (2) is below 0.05, both metrics gain at least .03 with the pool mean subtracted. If the ratio is 0.05 or more, no prediction is made. All numbers are reported whatever they are.
- No other metric or model is scored on these images in E22a. Script: `code/pipal_val_check.py`, output `results/exp/stage9/pipal_val_check.json` (no ratings in the file).

**E22b — transfer from KADID-10k in pool mode, with the predictions already stored (no new fit)**
- Predictors: the five stored heads fitted on KADID-10k (`results/exp/cross_heads/`: tabpfn = FF-TabPFN, tabicl, net-e6-c320-f2, fr-cnxt-e6-c320, fr-dinos-e6-c320) and their equal-weight mean RCME-X, exactly as scored before in pair mode; and each single feature of the groups pix and dfr, with its sign taken from its correlation on KADID-10k.
- Targets: TID2013 (pool-relative by its procedure): pool mode is the tested form. LIVE and CSIQ (not pool-relative): pair mode stays the method; pool mode is computed as a control, and the prediction written now is that it lowers the SROCC there.
- Pool mode: the pool mean of the predictions is subtracted (main form); pool z-score and rank inside the pool are reported as side forms.
- Main number: pooled SROCC on all 3,000 TID2013 images of FF-TabPFN in pool mode minus pair mode, with a 95 % percentile interval from 2,000 resamples of the 25 references (whole pools, seed 0). Prediction written now: positive for every trained head and for every classical metric.
- Wording rule. If pool mode is higher than .921, the best published KADID-10k to TID2013 value that we know (BiRQA, pair mode), the paper may say so only with both numbers side by side and the sentence that pool mode uses the other distorted versions of the same reference in the target database, which published models do not use. Pair-mode values stay in every table.
- Script: `code/pool_transfer.py`, output `results/exp/stage9/pool_transfer.json`.
- The transfer to the PIPAL training set (E12, not yet scored) will also be given in pool mode. Because point 3 above already looked at single features on these ratings, that number counts as expected, not as a test.

**What is not claimed.** Pool mode is a different inference setting (it needs the pool). No result of pool mode will be put next to a pair-mode result of another paper without that statement. Development continues on the development data named above; the protocol of every final test of the new model will be written here before it is run.

### 2026-12-23 15:27 — Pool-relative ratings: results of E22a, E22b and of the sixth exploration script; pilot P1 fixed before it is run

**Sixth exploration script** (`code/explore/pool_explore5.py`, inner folds only; announced in the entry before). ExtraTrees, pooled SROCC of inner-fold predictions; features X, pool z-scored copies Xz, both together:
TID2013 (10 splits) .9582, .9654, .9659 (both forms above X in 10 of 10 splits; X with the pool mean of the predictions removed: .9646). CSIQ .9775, .9722, .9773. LIVE .9816, .9774, .9812. KADID-10k (2 splits) .9629, .9624, .9632. So pool-relative copies help where ratings are pool-relative and cost nothing where they are not, when the regressor may choose.

**E22a, run once at 15:22 after commit 43f6498** (`results/exp/stage9/pipal_val_check.json`).
- 1,000 images, 25 references, 40 images each, all with distortion code 10.
- (1) Version. PSNR .255 (published: .255 for 2021, .234 for 2022); SSIM .389 (published .340 and .319). Sum of absolute differences .049 against .090, so by the rule the file is the **NTIRE 2021 validation set**. PSNR matches the 2021 value to three decimals; our SSIM (scikit-image on grey levels) is higher than both published values, so SSIM alone would not have decided.
- (2) Ratio of the SD of the per-reference mean rating to the SD of all ratings: **0.176**. By the reading fixed in advance, the validation ratings are not pool-relative among the 40 released images of a reference; they belong to a larger rated pool.
- (3) Pool mode: PSNR .255 to .412 (pool mean removed) and .387 (pool z-score); SSIM .389 to .583 and .576. Mean SROCC inside a reference: .379 and .597. No prediction had been made for a ratio of 0.05 or more.
- Reading, written after the result. The between-pool share of the rating variance is 0.176 squared, about 3 %. The pool means of PSNR and SSIM are mostly effects of the image content. Removing them therefore helps these two metrics although the ratings are not strictly pool-relative. This says nothing yet about a trained model. The published bars on this set are those of the 2021 validation set (best single model that we know: JSPL .874 with extra unlabelled data, .868 without).

**E22b, run once at 15:20 after commit 43f6498** (`results/exp/stage9/pool_transfer.json`). The pair-mode numbers were reproduced exactly (assertion in the script).
- KADID-10k to TID2013, pooled SROCC, pair mode to pool mode (pool mean removed), change, 95 % interval of the change:
  FF-TabPFN .9169 to .9363, +.0195 [+.0102, +.0280] (the main number); TabICL .9179 to .9359, +.0180 [+.0086, +.0271]; TOPIQ-FR .9131 to .9357, +.0226 [+.0116, +.0332]; ConvNeXt-T .9189 to .9380, +.0190 [+.0104, +.0268]; DINOv2 ViT-S .9108 to .9314, +.0206 [+.0102, +.0299]; RCME-X .9223 to .9419, +.0196 [+.0103, +.0279]. With the pool z-score: .9367, .9370, .9365, .9382, .9319, .9426.
- Prediction "positive for every trained head": held (6 of 6). Prediction "positive for every classical metric": **failed for 3 of 14** with the pool mean removed (FSIM −.0047, MS-SSIM −.0012, VSI −.0065; these three gain with the pool z-score: +.0155, +.0267, +.0047). The other 11 gain +.002 to +.034. The four learned single metrics gain +.004 to +.062.
- Controls. LIVE: all six heads lose, −.0137 to −.0156, as predicted. CSIQ: all six lose, −.0188 to −.0218, as predicted. Single features do not all follow: on LIVE four of 18 gain (PSNR +.049, FFT phase +.008, LPIPS-VGG +.002, TOPIQ-FR +.001), on CSIQ one (PSNR +.007).
- Against the published value: RCME-X in pool mode has .942 and the single ConvNeXt-T .938; the best published pair-mode value known to us is .921. The wording rule of the entry before applies.

**Pilot P1 (development data only): does training inside pools carry over to a network?** Script `code/pool_pilot.py`.
- Network and optimiser of `fr_nets.py` (ConvNeXt-T), 2 epochs, crop 256, seed 0. Training: 158 of the 198 PIPAL training references; 40 held out (RandomState(0)). Variants: std (random batches, usual loss), stdp (batches of 2 references x 4 versions, usual loss), pool (same batches, loss on scores and ratings minus their pool mean in the batch), anch (as pool, score = s(D,R) − s(R,R)).
- Main number: SROCC on KADID-10k in pair mode, pool minus std. Reading fixed now: +.02 or more: the principle carries over, the full design uses it. Between −.01 and +.02: undecided; both variants are run with a second seed before anything is concluded. −.01 or less: it does not carry over to this network; the training claim then rests on the linear result of the entry before, and the design is changed.
- Side numbers: the 40 held-out PIPAL references in pair and pool mode; stdp separates the effect of the batches from the effect of the loss; anch is kept if it is not more than .005 below pool on KADID-10k.
- KADID-10k is a development target here. LIVE, CSIQ and TID2013 are not read by the script.

### 2026-12-23 15:46 — Pool-relative ratings: seventh exploration script (pool-aware fit of a non-linear regressor); pilot P2 fixed before it is run

**Seventh exploration script** (`code/explore/pool_explore6.py`; development data only: ratings of the training references of split 0, the PIPAL training set, and KADID-10k as development target of PIPAL-fitted models in pair mode. LIVE, CSIQ and TID2013 are not read in part 2).
1. Spread of the ratings inside a pool (training references of split 0; PIPAL training set). Mean pool SD divided by the SD of all ratings, and coefficient of variation of the pool SD: TID2013 .999, .032; KADID-10k .992, .046; LIVE .989, .061; CSIQ .976, .117; VCL@FER .988, .061; PIPAL training set .990, .143. The spread inside a pool is about as constant in KADID-10k as in TID2013, so it does not separate the two kinds of rating. The constant pool mean does (TID2013 .004, PIPAL .029, the others .12 to .18). The rule of the entry of 15:18 stays as it is.
2. Fitted on the PIPAL training set, applied to KADID-10k in pair mode (57 frozen features; the PIPAL-trained TOPIQ feature is left out; none of the 57 was trained on KADID-10k ratings). Forms: usual (features x, rating y); Mundlak form (features x and the pool mean of x; in pair mode the pool mean is replaced by the average pool of the training set, the same vector for every test pair; in pool mode by the test pool's own mean); centred fit (x and y minus their pool means; pair mode = x minus the average pool mean); z form (as centred, divided by the pool SD).
   - Ridge (alpha 100), all 57 features: usual .8915; Mundlak pair mode .9008, pool mode .9062; centred fit .8991; z form pair mode .8688, pool mode .9152. Eleven classical metrics only: usual .7398; Mundlak pair mode .8988, pool mode .8999; centred fit .8978; z form .7943, .8766.
   - ExtraTrees (300 trees, minimum leaf 3, a third of the features per split, seed 0), all 57: usual .9055; Mundlak pair mode **.9258**, pool mode .9223; centred fit .9264; z form pair mode .9249, pool mode .9086. Eleven classical metrics only: usual .8044; Mundlak pair mode .9038, pool mode .9016; centred fit .8988; z form .8938, .8927.
   - Reading. The gain of a pool-aware fit holds for a non-linear regressor too: +.020 with all features, +.099 with the classical metrics alone, in pair mode, that is with one pair per call at test time. The Mundlak form and the centred fit are equal within .001 to .005. For the linear model the pool mode helps even on this database with absolute ratings (the transferred between-pool part of the prediction is poor); for ExtraTrees it does not. No rule is derived from that yet.
   - Published values for models trained on PIPAL and tested on KADID-10k, as collected in `.work/audit/v21/protocols.md` (still to be checked against the papers): .717 (supervised) and .776 (with extra unlabelled data). KADID-10k is a development target here: the form was chosen among six forms and two regressors on it, so .926 is a development number, not a test result. The usual fit already has .906, so most of the distance to the published values comes from the frozen features (which were trained on other data: BAPPS, the PieAPP set, KonIQ-10k) and not from the pool-aware fit. Both facts are to be stated wherever the number is used.
   - Choice for what follows: the Mundlak form is the main form of the feature models, because one fitted model serves pair mode and pool mode.

**Pilot P2 (inner folds only), fixed before the run.** Script `code/pool_feats_inner.py`, queued after the first two variants of P1. TabPFN (same seeds, same three inner folds as `tabpfn_head.py`) on the 119 features plus their pool z-scores, against the stored column tabpfn-base; TID2013, CSIQ, LIVE; ten splits; training references only.
- Reading fixed now. TID2013: a gain of at least .004 in the mean pooled SROCC in at least 8 of 10 splits: the pool-relative copies go into the in-context model for the within-database test on TID2013. CSIQ and LIVE: a change inside ±.002 counts as no cost; then one model with the copies is used for every database. A loss of more than .002 on CSIQ or LIVE: the copies are used only for databases that the rule of the entry of 15:18 marks as pool-relative.
- The script also prints the same numbers after the pool mean of the predictions is removed. These are side numbers.

**Operations.** At 15:30 I stopped the PIPAL feature extraction of E12 (job `e12_extract`, in its second pass) so that the pilots can run; it is queued again as `e12_extract_b` and resumes from its stored chunks. The laptop GPU reaches 85 to 87 degrees C at about 40 W; the jobs pause above 83 degrees C and run about a third of the time. No result is affected.

**Not yet scored, protocol still to be written before any scoring:** PIPAL-fitted models on LIVE, CSIQ, TID2013, VCL@FER and LIVE Multiply Distorted. These stay untouched until the models are fixed on the development data.

### 2026-12-23 17:09 — Pool-relative ratings: pilot P1 (variants std and pool), check of the model code, prior work read and claims narrowed, one published value corrected, further pilots fixed before they are run

**Pilot P1, variants std and pool** (`code/pool_pilot.py`, protocol in the entry of 15:27; PIPAL-trained ConvNeXt-T, 2 epochs, crop 256, seed 0; 158 training references, 40 held out). Outputs `results/exp/stage9/pool_pilot_std_e2_s0.json`, `pool_pilot_pool_e2_s0.json`.

| | std (usual loss, random batches) | pool (loss inside pools) |
|---|---|---|
| KADID-10k, pair mode, SROCC (main number) | .8383 | .8645 |
| KADID-10k, pair mode, PLCC | .8166 | .8105 |
| KADID-10k, pool mean of the predictions removed, SROCC | .8764 | .8665 |
| KADID-10k, mean SROCC inside a reference | .8872 | .8752 |
| 40 held-out PIPAL references, pair mode / pool mode / inside a reference | .8178 / .8246 / .8129 | .7815 / .8291 / .8220 |

- Main number: pool minus std on KADID-10k in pair mode = **+.0261**. By the reading fixed at 15:27: "+.02 or more: the principle carries over, the full design uses it." The loss inside pools is the loss of the main model for pool-relative databases. This is one seed and one network; the size of the gain is not a claim of the paper, the direction is tested again in the final tests with three seeds.
- Level check (`code/explore/pool_explore7.py levels`, written after the std result was seen, so it is a description, not a test). On KADID-10k the ratings have a between-pool part (SD of the pool means divided by the SD of all ratings: .117). Predicted against rated pool means over the 81 references: std Pearson −.381, Spearman −.408 (SD share of the predicted pool means .160); pool Pearson +.219, Spearman +.206 (SD share of the predicted pool means .099). Pool mean of the predictions removed with weight 0, .25, .5, .75, 1: std .8383, .8511, .8622, .8709, .8764; pool .8645, .8670, .8682, .8680, .8665.
- Reading of the level check. The network trained with the usual loss on PIPAL gives the pools of KADID-10k levels that run against the rated levels. This is what the usual loss asks for on PIPAL: all pools have the same mean rating there, so a network that sees stronger distortions in one pool has to raise that pool as a whole. With the loss inside pools the level is left free. It comes out weakly in the right direction (+.22 instead of −.38), and removing it changes the SROCC by .004 at most (std: by .038). The gain of +.026 in pair mode is therefore a repaired level, not a better order inside the pools: inside a reference of KADID-10k the variant pool is .012 lower than std (.8752 against .8872), inside the held-out PIPAL references it is .009 higher (.8220 against .8129). Whether the lower value inside the KADID-10k references comes from the batches (two references per batch instead of eight) or from the loss is what the variant stdp separates. On the held-out PIPAL references the variant pool is .036 lower in pair mode (.7815 against .8178) and .0045 higher in pool mode (.8291 against .8246): on a database with equal pool means a free level counts as error in pair mode, and pool mode is the matching setting there.
- The same pattern in a published model, from numbers that were already computed (feature `dfr_topiq_pipal` = the public TOPIQ-FR weights trained on PIPAL; E22b and the feature table of KADID-10k): mean SROCC inside a reference against pooled SROCC in pair mode: KADID-10k .9275 against .8947, CSIQ .9563 against .9075, LIVE .9521 against .9432, TID2013 .8794 against .8198. For the six predictors fitted on KADID-10k (absolute ratings; five heads and their mean) the same gap is −.004 to −.001 on LIVE and +.004 to +.007 on CSIQ. So the published PIPAL-trained network orders the versions of one reference much better than its pooled numbers on databases with absolute ratings show.

**Identity used in the analysis** (`code/explore/pool_explore7.py`, part 1). When all pools have the same mean rating, pooled PLCC = PLCC inside the pools x sqrt(1 − share of the prediction variance that lies between pools). Checked on the training references of split 0 of TID2013 (FF-TabPFN inner folds: .9693 x sqrt(1 − .006) = .9665, pooled .9666; SSIM .6920 x sqrt(1 − .039) = .6783 = pooled) and on the PIPAL training set, where the pool means are only nearly equal (PSNR .5683 x sqrt(1 − .512) = .3969, pooled .4030; MDSI −.7024 x sqrt(1 − .346) = −.5678, pooled −.5706). This is not a new result: it is the decomposition of a total correlation into a between-group and a within-group part (Robinson 1950; within-and-between analysis), with a between-group share of zero on the side of the ratings. The paper cites it and does not claim it.

**One published value corrected.** The entry of 15:46 named .717 and .776 as the published values for models trained on PIPAL and tested on KADID-10k, "still to be checked against the papers". Checked now (reports `.work/audit/v22/bars_cross.md` and `bars_cross_verify.md`, two independent readers; and our own stored numbers):
- .776 (JSPL, which also uses unlabelled images of the KADID-10k type), .718 (IQT retrained by the JSPL authors) and .717 (JSPL network and LPIPS, supervised only) are printed as quoted (JSPL supplement, Table B).
- But the public TOPIQ-FR weights trained on PIPAL reach **.8947** on all of KADID-10k in our own run (pair mode; the same run gives .9432 on LIVE and .9075 on CSIQ, against .939 and .908 in the TOPIQ paper, so it is the right checkpoint). Shen et al. (CVPR 2025, arXiv 2412.16939, Table 1) print .895 for TOPIQ-FR author weights on KADID-10k.
- The bar for "trained on PIPAL, tested on KADID-10k, pair mode" is therefore **.895**, not .776. The development number .926 of the entry of 15:46 (ExtraTrees, Mundlak form) is .03 above this bar, not .15. I had given the user the wrong comparison in chat; it is corrected in the next report.

**Published values as verified by the two readers** (best value that could be read; SROCC, pair mode). Trained on PIPAL: LIVE .941 (M2DANet; TOPIQ .939); CSIQ .925 (PSIM; TOPIQ .908); TID2013 .838 (PSIM; IQT-Mixed .826); KADID-10k .895 (TOPIQ-FR public weights, see above). One printed value is doubtful and is named as such wherever the bar is used: EGB (CVPRW 2021) prints .9034 for PIPAL to TID2013 with a LIVE value of only .8561, a PSNR baseline on LIVE of .7379 and no description of the test protocol. Trained on KADID-10k: LIVE .977 (BiRQA); CSIQ .970 (BPCLIP; TOPIQ .969); TID2013 .921 SROCC (BiRQA; its .925 is the PLCC); public PIPAL images .71 (TOPIQ-FR, in arXiv 2612.26873); PIPAL validation set of NTIRE 2021 (1,000 images) .801 with unlabelled data and .770 supervised (JSPL). Several of these papers do not state the test crop; PSIM and BiRQA test at full resolution. Papers behind a paywall could not be read, so "best" means best among the papers that were read.

**Prior work read after the approval of the design, and what the paper may claim** (reports in `.work/audit/v22/`: `afine.md`, `mixed_training.md`, `prior_withinfit.md`, `upiq_and_protocols.md`, `novelty2.md` and its second reader `novelty2_verify.md`; I read arXiv 2503.13074 and arXiv 2612.26873 myself).

Not claimed, because it is published:
1. That ratings collected inside one reference cannot be compared across references: PieAPP (2018), Mikhailiuk et al. (QoMEX 2018, for TID2013), Zerman et al. (2018), Perez-Ortiz et al. (2019), the CID22 paper, the TID2013 authors themselves (Electronic Imaging 2020), arXiv 2609.20247 and arXiv 2612.26873 (both keep PIPAL out of pooled training or evaluation for this reason).
2. That the mean rating per reference is fixed in TID2013 (540 points over 120 images = 4.5 per observer and reference) and in the PIPAL Elo scores (every update gives one image what the other loses): an elementary consequence of the published procedures. We state it with the measured ratios (.004 and .029) as a consequence, not as a finding.
3. The identity above.
4. Subtracting the mean score of each image set from metric values before all images are looked at together: the PIRM 2018 challenge report (Blau et al., arXiv 1809.07517, Sec. 5) does it for the human scores and for eight measures, as one analysis step without numbers. Per-source slope and offset corrections of predictions: Keimel et al. (ICASSP 2010). A pooled correlation of score differences inside a segment exists in machine translation evaluation (arXiv 2509.25546).
5. Training on differences or pairs inside one reference: PieAPP; RQI (arXiv 2503.13074: all pairs of one scene, target = rating difference, on KADID-10k, PieAPP and PIPAL separately, any image as reference); A-FINE (arXiv 2503.11221: same-content triplets, TID2013, KADID-10k, PIPAL and DiffIQA together); RQ-Net (per-scene median and deviation inside the loss); FDIM; least squares inside cells of one distortion type and level across references (arXiv 2612.26873).
6. Scoring several images jointly: PRIQ (arXiv 2304.03766; no-reference, random sets, a learned mean of the set as pseudo-reference); multiple-stimulus prompts for large multimodal models (Wu et al., ECCV 2024).
7. Correlation per reference next to pooled correlation: RQI (KADID-10k and three super-resolution sets), Hanhart et al. (2013), the CID22 paper (Table 2), several HDR and video studies, pair agreement inside a reference in A-FINE and in arXiv 2610.05967 (TID2013 among others). For TID2013, two papers of the database authors (EUVIP 2014, DOI 10.1109/EUVIP.2014.7018376; MMET 2018, DOI 10.1109/MMET.2018.8460285) could not be read: only the abstract of the first is open, and it describes a modified SROCC for noisy MOS. Until they are read, nothing is claimed about being first to report correlations per reference on TID2013.
8. The mean of the features of a group as an extra input: Mundlak (1978) for linear panel models; marginal transfer learning (Blanchard et al., arXiv 1711.07910) for general predictors; the pseudo-reference of PRIQ. The equality between the Mundlak form and the within-group fit holds for linear models only; for the regressors used here it is an analogy.
9. A fidelity score that is zero for the reference itself: distance-type metrics (LPIPS, DISTS, PieAPP) have it by construction. The anchor of the network (score of the reference against itself subtracted) carries this property over to a regression-type network; it is a design choice, not a claim.

Claims that both readers could not find in the literature, in the narrow form in which the paper will state them, each next to its nearest prior work:
- C1 (measurement). How much the equal pool means of TID2013 and PIPAL lower the pooled correlation of full-reference metrics and trained models, with the matching control on databases with absolute ratings (numbers of E22a, E22b, exploration 5 to 7). Nearest: QoMEX 2018 and arXiv 2612.26873, which compare two sets of human scores, not metrics.
- C2 (inference). Pool mode as a named setting with a rule for its use: the pool mean of the PREDICTIONS is removed when, and only when, the ratings of the target database are pool-relative; pair mode is always reported next to it. Nearest: the PIRM 2018 step, which centres the human scores too and gives no numbers.
- C3 (training). A loss whose between-pool part is kept for databases with absolute ratings and left out for databases with pool-relative ratings in one joint training, and the evidence that the usual loss on pool-relative ratings damages the predicted levels on databases with absolute ratings. Nearest: A-FINE and RQI, which use differences inside a reference for every database and so give up the absolute levels everywhere.
- C4 (feature model). The Mundlak form (features plus pool mean of the features) with a tabular in-context regressor for full-reference quality, with the average training pool standing in when only one pair is given. Nearest: PRIQ and marginal transfer learning.
No sentence of the form "first to" is used for training inside references, for joint scoring of a set, for evaluation per reference, or for the pool-mean device.

**Check of the model code** (`code/poolfr.py`; three independent readers, findings in `.work/audit/v22/poolfr_code_check.txt`; every finding was judged by me, all were valid). Changes made before any run of this script:
- Loss in "level replaced" form. With p = a_k + b_k q the judged score of database k: for a pool of a pool-relative database p' = p − mean(p) + mean(t) over the members of the pool in the batch; for a pool of an absolute database p' = p. The usual loss (smooth L1 with beta .5, plus half the correlation loss) is applied to (p', t). On absolute pools this is exactly the usual loss (self-test: 1.450879 = 1.450879). With squared error the level-replaced form equals the minimum over a free constant per pool, that is the within-pool part of the error (self-test: 3.757776 both ways). The earlier form (within part + beta x between part) was not equal to the usual loss on absolute pools under smooth L1 and the correlation term; the option beta is dropped.
- The anchor is not trained when all training pools are pool-relative: s(R, R) cancels inside a pool. This is a finding of the check, and it changes the pilot plan (next point).
- Judgement layer: with the anchor every database has a free offset (the rating that an undistorted image would get in that study), started at the mean over the training pools of the highest standardised rating in the pool; its parameters are trained with ten times the learning rate of the head and without weight decay. The head is computed in 32-bit floats (differences inside a pool are small; bfloat16 keeps 8 bits).
- Data guards: PIPAL is loaded as the 198 public training references without A0028 and A0218 (the photographs of KADID-10k I71 and I38), fixed in the code and asserted (22,968 rows), independent of files that are not in the repository. A0165 has 26 consistent keypoints with CSIQ `aerial_city` (threshold 25, `results/logs/overlap_pipal.log`): it is never trained on. TID2013 and LIVE both hold Kodak photographs: the script refuses to train on one and predict the other. New check at 16:50 (`code/check_overlap.py pipal vclfer,livem`, log `results/logs/overlap_pipal_extra.log`): PIPAL against VCL@FER 0 of 200 references shared (strongest match 21 keypoints), PIPAL against LIVE Multiply Distorted 0 of 200 (strongest 21).
- Scoring guards: `score` refuses LIVE, CSIQ, TID2013, VCL@FER and LIVE Multiply Distorted without `--final`; every scoring is written to `results/exp/poolfr/scorings.log`; scores of another training run of the same name are refused; the held-out rows are rebuilt and compared; a training run does not replace an existing one without `--overwrite=1`; unknown options stop the script. Ratings of rows that are not trained on are not loaded into the training process.
- Checks after the changes: self-test passed (10 points; pool scores equal the scores of the pair-wise network to 1e-7); a trial run of the mixed path on the CPU (3 steps, KADID-10k absolute + PIPAL pool-relative, split 0, 40 PIPAL references held out, prediction, prediction again in a second process, scoring) ran through.

**Deviation from the plan of 15:27: variant anch is not run; it is replaced.** In `pool_pilot.py` the variant anch trains with the loss inside pools, where the anchor cancels, and saves no weights. It would equal the variant pool up to an untrained subtraction and could not be separated from run-to-run noise. Replacement, fixed now, before it is run:

**P1c (`p1-within`).** `code/poolfr.py train --data=pipal:rel --loss=within --anchor=0 --holdout=pipal:40 --epochs=2 --crop=256 --seed=0`, then `score` on KADID-10k and on the 40 held-out PIPAL references. Same network, optimiser, crop, batches (2 references x 4 versions) and held-out references as the variant pool; differences: A0165 is not trained on, the head runs in 32-bit floats, the correlation part of the loss is computed on the level-replaced values. s(R, R) is stored for every scored row, so both forms come from the same weights.
- Code check: KADID-10k pair-mode SROCC of the form s(D, R) within .015 of the variant pool of `pool_pilot.py`. If not, the difference is traced before any further run of `poolfr.py`.
- Anchor at prediction, untrained: s(D, R) − s(R, R) against s(D, R), KADID-10k, pair mode. Prediction written now: the anchored form is not lower. Reason: the part of the score that depends on the reference alone is the same for all members of a pool, so the loss inside pools does not train it; it stays what the initial weights make of it, and the anchor removes it at the undistorted image. Reading: models trained on pool-relative databases alone are reported with the anchor only if it gains at least .005; otherwise without it. Whatever the outcome, it does not decide the anchor of the mixed model, which is trained (next point).

**Mixed pilots (development data only), fixed now, before they are run.** Three runs of `code/poolfr.py`, 2 epochs, crop 256, seed 0, training data: the 65 training references of split 0 of KADID-10k (absolute; 8,125 rows) and 157 PIPAL training references (pool-relative; 18,212 rows; 40 held out, A0165 left out):
`mx-split-a1` (--loss=split --anchor=1: the approved design), `mx-usual-a0` (--loss=usual --anchor=0: usual joint training on the same batches, with an offset and a scale per database), `mx-split-a0` (the design without the anchor).
Development targets: the 16 test references of split 0 of KADID-10k (2,000 rows, pair mode) and the 40 held-out PIPAL references (pool mode and pair mode). These KADID-10k references were test references of the earlier within-database study; for the new model they are development data and are not reported as a test.
- These targets come from the two training databases. They cannot show whether the split loss transfers better to other databases; that is tested once, on the untouched databases, by a protocol that will be written here before. No choice between split and usual is made from the pilots.
- Go or stop for the large runs: `mx-split-a1` is not more than .010 below `mx-usual-a0` on the KADID-10k development references in pair mode, and not more than .010 below on the PIPAL development references in pool mode. Otherwise the cause is searched first.
- Anchor: kept in the main model if `mx-split-a1` is not more than .005 below `mx-split-a0` on the KADID-10k development references in pair mode.
- Predictions written now: on the PIPAL development references in pair mode the usual loss is at least as high as the split loss (it also fits the equal pool means); in pool mode the two are within .005; on the KADID-10k development references the three runs are within .010.
- Before these runs a trial run of 5 steps on the GPU (`p1_drygpu`) tries the same command out; it is not a result.

**E23, fixed now, before it is run: how many versions of a reference does pool mode need?** (`code/pool_size.py`, CPU, the stored predictions of E22b on TID2013. E22b has already scored these predictions in pool mode, so E23 describes that result more closely; it is not a new test of a model.)
- Each pool of 120 versions is cut at random into groups of k (k = 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 30, 40, 60, 120; 200 repetitions, seed 0). plain: the mean prediction of the group is removed. shrunk: k / (k + kappa) times the group mean is removed, kappa = within-pool variance divided by between-pool variance of the predictions, estimated without any rating in two ways: from the predictions on TID2013 (target form) and from the out-of-fold predictions on KADID-10k (source form, needs no target data).
- Why. The mean of a small group is a noisy estimate of the level of the pool; the variance of this noise is the within-pool variance divided by k. Removing it pays only when this is smaller than the between-pool variance of the predictions. From E22b (FF-TabPFN .9169 to .9363) the between-pool share of the prediction variance should be near 4 %, so kappa near 23.
- Predictions written now. (i) plain: below pair mode for k up to 10, above pair mode from k = 40. (ii) shrunk, target form: never more than .001 below pair mode; at k = 24 at least 40 % of the gain of the whole pool. (iii) kappa of the source form is larger than kappa of the target form (on KADID-10k part of the between-pool variance of the predictions is real), so the source form gains less.
- Control: the group of an image = the five levels of its distortion type (not a random part of the rated pool). Prediction: below .85, far under pair mode, because differences between distortion types are part of the ratings. Pool mode needs the rated pool or a random part of it.
- Main predictor FF-TabPFN; all six predictors of E22b are reported. Output `results/exp/stage9/pool_size.json`.

**Order on the laptop GPU** (`.work/queue/gpu_jobs.txt`): p1_pool, trial run, P2 (fixed at 15:46), P1c, variant stdp, the three mixed pilots, then the feature extraction of E12 again. The new jobs wait for a marker file that I set after this entry is committed.

**Candidates for an external check, not yet obtained.** Scores of TID2013 on a scale that is comparable across references exist: the re-scaled TID2013 of Mikhailiuk et al. (JOD per image, DOI 10.17863/CAM.21517, a file of 302 KB, CC BY 4.0) and UPIQ. No paper gives the correlation of metrics with the original and with the re-scaled scores side by side. A protocol for this check will be written here before the file is opened; the download waits for the owner's word.

**Plan of the final tests** (protocols still to be written here before any of them is scored): (F1) trained on PIPAL alone, usual loss against the loss inside pools, for the network of this project and for the TOPIQ-FR architecture, three seeds, tested in pair mode on KADID-10k, LIVE and CSIQ and in both modes on TID2013, against the published values above; (F2) joint training on KADID-10k (absolute) and PIPAL (pool-relative): split loss against usual loss against KADID-10k alone; (F3) the feature model in the Mundlak form with the in-context regressor; (F4) the measurement of C1 for all metrics, with the re-scaled TID2013 scores as external check. LIVE, CSIQ, TID2013, VCL@FER and LIVE Multiply Distorted stay untouched for every model fitted on PIPAL until then.

### 2026-12-23 17:14 — E23 (how many versions of a reference pool mode needs): result

Run once at 17:13, after commit 2c683c1 (`code/pool_size.py`; output `results/exp/stage9/pool_size.json`; target TID2013, stored predictions of E22b; 200 random cuts of every pool into groups of k).
- FF-TabPFN (main predictor): pair mode .9169, whole pool .9363. Plain form (group mean removed): k = 2 .6612, 5 .8453, 10 .8935, 15 .9085, 20 .9164, 24 .9203, 40 .9279, 60 .9321, 120 .9363. Prediction (i) held: below pair mode up to k = 10 (and still at k = 15, −.005 to −.011 for the six predictors), above from k = 40. The crossing is near k = 20 for all six predictors (at k = 20: −.0030 to +.0028).
- Shrunk form with kappa from the TID2013 predictions (34.1; six predictors 28.4 to 36.8): k = 2 .9176, 5 .9194, 10 .9219, 24 .9265, 40 .9295, 60 .9319, 120 .9353. Prediction (ii) held: for no k and no predictor is it below pair mode (smallest change +.0006); at k = 24 it has 49 % of the gain of the whole pool (six predictors: 47 % to 54 %). With the whole pool it is .001 below the plain form.
- Source form (kappa from the out-of-fold predictions on KADID-10k): prediction (iii) held only in a degenerate way, and the form is of no use as defined. The between-pool variance that the analysis of variance estimates there is not positive: the pool means vary less than the means of random groups of 125 would (FF-TabPFN: mean square between pools .951, within pools 1.089), because every pool of KADID-10k holds the same 25 distortion types at the same 5 levels. kappa is then unbounded, nothing is removed, and the source form equals pair mode for every k and every predictor. I had not foreseen this. The value of 23 that I wrote down for kappa in advance was also too low: the registered estimator gives 34, and the plain ratio of the within-pool variance to the variance of the 25 pool means gives 27.
- Control, groups = the five levels of one distortion type: .7912 (FF-TabPFN) and .7939 (RCME-X), far below pair mode, as predicted (below .85).
- Reading. On TID2013 and for these six predictors, removing a plain group mean pays only from about 20 versions of a reference, drawn at random from the rated pool; with fewer versions it lowers the correlation, with five versions by .07. Shrinking with a kappa estimated from the predictions on the target pools (no rating is used) never lowered it. A group that is not a random part of the rated pool is harmful. Pool mode is therefore a setting for databases with large rated pools, and the paper states it with these limits and shows the numbers for small groups. A way to choose kappa without any target data is not available from this analysis.

### 2026-12-23 17:19 — TOPIQ-FR architecture in the model code; pilots P3 fixed before they are run

**Why.** The public TOPIQ-FR weights trained on PIPAL give the highest value known to us for a PIPAL-trained model on KADID-10k (.8947). The claim about the loss is strongest when it is shown on that architecture, with nothing changed but the loss. The option files with which its authors trained the full-reference models are not public (report `.work/audit/v22/topiq_recipe.md`); the paper gives: ResNet50 from ImageNet with fixed batch norm, AdamW, one learning rate 1e-4, weight decay 1e-5, cosine schedule, crops of 224 on PIPAL, flips, MSE on ratings scaled to 0..1, up to 200 epochs with early stopping on the validation set. Batch size and the number of epochs actually used are not given.

**Code** (`code/poolfr.py`): `--bb=topiq` trains the TOPIQ-FR network (class CFANet of the pyiqa package 0.1.14.1, ResNet50 from ImageNet, the rest new) in the same pipeline as the network of this project: same batches of whole pools, same loss family (usual / inside pools / split), same crop rule, same moving average of the weights. The network is cut into the same two halves (features of an image; comparison with the features of its reference), so that s(R, R) is available. `selftest topiq`: with the public PIPAL weights the cut form gives the same scores as the pyiqa class (largest difference 0 on random images), the anchored score of a reference against itself is zero, and the batch norm of the backbone stays fixed in training mode. `adopt` stores public weights in the form of a training run, so that the same prediction and scoring code runs on them. New option `--wd` (weight decay; default as before).

**P3a (`tq-public`): the public PIPAL weights through our prediction code, KADID-10k (development target), pair mode.**
- Code check: the plain form s(D, R) must give the SROCC of the stored feature (.8947) within .002 (the stored feature was computed by the pyiqa package in 32-bit floats; the prediction code here uses bfloat16 in the backbone).
- Anchor on a published network trained with the usual loss: s(D, R) − s(R, R) against s(D, R). No direction is predicted. For a gain: if the network compensates the content by an additive term (it has to give all pools of PIPAL the same mean), that term is also in s(R, R) and is removed. Against: if it compensates through the size of its response to the differences, s(R, R) holds nothing of it; and pairs without any difference were not in its training data. Reading: a gain of at least .010 makes "public PIPAL weights with the anchor" a candidate for the final tests (protocol to be written first); between −.005 and +.010 it is reported as a side number; a loss of more than .005 is reported as the finding that the anchor alone does not repair the level of a network trained with the usual loss.
- Note: the public weights were trained by their authors on all 200 PIPAL training references, which include the photographs of KADID-10k I71 and I38 (A0028, A0218) and of CSIQ `aerial_city` (A0165). This holds for every published PIPAL-trained model.

**P3b (`tq-usual`, `tq-within`): the TOPIQ-FR architecture trained on PIPAL in our pipeline, usual loss against the loss inside pools.**
`--bb=topiq --data=pipal:rel --holdout=pipal:40 --crop=224 --pools=4 --per=4 --lr=1e-4 --lr_bb=1e-4 --wd=1e-5 --epochs=6 --seed=0 --anchor=0`, once with `--loss=usual` and once with `--loss=within`; 157 training references (18,212 rows), the same 40 held-out references as in P1. Development targets as in P1: KADID-10k in pair mode (main number), the 40 held-out PIPAL references.
- Main number: `tq-within` minus `tq-usual`, SROCC on KADID-10k in pair mode. Reading as for P1: +.02 or more: the loss carries over to this architecture; between −.01 and +.02: undecided, both runs are repeated with a second seed; −.01 or less: it does not carry over to this architecture, and the paper says so.
- The baseline is settled first. If `tq-usual` is more than .020 below the public weights (.8947) on KADID-10k, the settings (number of epochs, learning rate; at most three settings) are changed for the usual loss alone until it is within .020, or the three tries are used up and the gap is reported; `tq-within` is then run with the settings found for the usual loss. The loss inside pools gets no tuning of its own. In the queue a small check (`.work/queue/tq_check.py`) reads the KADID-10k score of `tq-usual` and lets `tq-within` start only if the baseline is within .020; otherwise `tq-within` is skipped until the baseline is settled.
- Side numbers: the level check (predicted against rated pool means on KADID-10k), the untrained anchor for `tq-within` (same reading as P1c), pool mode on the held-out PIPAL references.
- A trial run of 5 steps (`tq_drygpu`) tries the command out first; it is not a result. If the memory of the laptop GPU does not allow 4 pools x 4 versions at 224, the batch is reduced to 2 x 4 for both runs and that is noted with the result.

**Order on the laptop GPU after P2:** P1c, trial run, P3a, P3b (usual, then within), variant stdp of P1, the three mixed pilots, feature extraction of E12.

### 2026-12-23 18:15 — Results of P2, P1c and P3a (each run once, readings as fixed before)

**P2** (`results/exp/stage9/pool_feats_inner.json`; inner folds, ten splits, TabPFN). Mean pooled SROCC, 119 features against 119 features plus their pool z-scores: TID2013 .9593 against .9620 (+.0027, higher in 10 of 10 splits); CSIQ .9750 against .9749; LIVE .9805 against .9807. By the reading of 15:46 the gain on TID2013 is below .004, so the pool-relative copies do **not** go into the in-context model; on CSIQ and LIVE they cost nothing (inside ±.002). Side numbers: pool mean of the predictions removed, without the copies: TID2013 .9635 (+.0042), CSIQ .9574 (−.018), LIVE .9753 (−.005). Removing the pool mean of the predictions does on TID2013 all that the copies do, and it is the simpler form; it stays the only pool-aware step of the feature model inside a database.

**P1c** (`p1-within`, `results/exp/poolfr/score_p1-within_*.json`).
- Code check: KADID-10k, pair mode, form s(D, R): .8590, against .8645 of the variant pool of `pool_pilot.py`; inside the .015 fixed in advance. PLCC .8592, pool mode .8688, inside a reference .8790; predicted against rated pool means +.168.
- Anchor at prediction (not trained): s(D, R) − s(R, R) gives **.8702**, +.0112 over the plain form; predicted against rated pool means +.209. The prediction (not lower) held, and by the reading (gain of at least .005) models trained on pool-relative databases alone are reported with the anchor. On the 40 held-out PIPAL references: pair mode .7662 (anchored .7758), pool mode .8305, inside a reference .8204.

**P3a** (`tq-public`: the public TOPIQ-FR weights trained on PIPAL, through our prediction code, KADID-10k; `results/exp/poolfr/score_tq-public_kadid10k.json`).
- Code check: pair mode .8945 (PLCC .8956), against .8947 of the stored feature; inside .002. Pool mode .9173, inside a reference .9275; predicted against rated pool means −.02.
- Anchor: s(D, R) − s(R, R) gives **.9194**, a gain of **+.0249** without any training; predicted against rated pool means +.366. By the reading (gain of at least .010) "public PIPAL weights with the anchor" is a candidate for the final tests; its protocol is written here before LIVE, CSIQ or TID2013 are scored. Of the two mechanisms named in advance this speaks for the additive one: a good part of what the usual loss did to the level of a pool sits in the score that the network gives the reference against itself.
- What this number is and is not. It is a development number on KADID-10k, one run. It is .025 above the highest value known to us for a PIPAL-trained model on KADID-10k (.895), with the published weights themselves and one extra forward pass per reference. It is not yet a test result.

### 2026-12-23 19:22 — P3b, first setting of the baseline: not settled; second setting fixed before its run

**Result** (`tq-usual`: TOPIQ-FR architecture, PIPAL, usual loss, 6 epochs, 6,828 steps of 4 x 4, 55 minutes; `results/exp/poolfr/score_tq-usual_*.json`). KADID-10k, pair mode: SROCC **.8345** (PLCC .8436), pool mode .8648, inside a reference .8752, predicted against rated pool means −.153. That is .060 below the public weights (.8945), so by the rule the baseline is **not settled** and `tq-within` was not run (the check in the queue skipped it). The run is weaker than the public weights inside a reference as well (.8752 against .9275), so it is short of training in general, not only in its level. On the 40 held-out PIPAL references: pair mode .8236, pool mode .8288, inside a reference .8208.
Side number, same weights: s(D, R) − s(R, R) gives .8639 on KADID-10k (+.029; predicted against rated pool means +.054). Third model in which the untrained anchor gains (P1c +.011, public weights +.025). On the held-out PIPAL references the anchor costs .032 in pair mode (.7914), which is expected: there the pool means are equal by construction, and the network trained with the usual loss has learnt that.

**Second of at most three settings** (usual loss alone): `--epochs=18`, everything else unchanged (tags `tq-usual-e18`; about 2.8 hours). Reason: the authors train up to 200 epochs with early stopping; 6 epochs with a cosine schedule is the most likely shortfall, and the learning rate is the one they give. If this is within .020 of .8945, `tq-within-e18` runs with the same settings; otherwise the third setting is fixed in a further entry (candidates: longer still on the rented GPU; a lower learning rate for the backbone).
The differences to the authors' recipe that stay in both arms: batches of whole pools (4 references x 4 versions, one crop window per reference), smooth L1 plus correlation term in place of MSE, moving average of the weights, 157 of 200 training references, mixed precision in the backbone.

**Order:** variant stdp of P1 (running), `tq-usual-e18`, check, `tq-within-e18`, the three mixed pilots, E12.

### 2026-12-23 23:24 — Variant stdp of P1; P3b second baseline setting not settled; third setting (a declared deviation) fixed before its run

**Variant stdp of P1** (`results/exp/stage9/pool_pilot_stdp_e2_s0.json`; usual loss, but batches of 2 references x 4 versions as in variant pool). KADID-10k, pair mode: SROCC .8194 (PLCC .7985), pool mode .8489, inside a reference .8591. Held-out PIPAL: pair .8176, pool .8264, inside .8153. Against std (random batches, usual loss: .8383) the batches of whole pools **cost the usual loss .019** on KADID-10k; against stdp the loss inside pools gains +.045 (.8645), against std +.026 (the number read by the rule of P1). Two things follow. (1) The gain of P1 is not a gain of the batches; the batches alone go the other way. (2) A baseline with the usual loss must not be trained on batches of whole pools, or it is handicapped. That was the case in both baseline runs of P3b so far.

**P3b, second setting** (`tq-usual-e18`, 18 epochs, 20,484 steps, 3.2 hours). KADID-10k, pair mode: **.8501** (PLCC .8583), pool mode .8718, inside a reference .8832, predicted against rated pool means −.243; anchored form from the same weights .8676 (+.018; fourth model in which the untrained anchor gains). Held-out PIPAL: pair .8148, pool .8246, inside .8159 (slightly below the 6-epoch run: more epochs no longer help on PIPAL itself). .044 below the public weights: **not settled**; `tq-within-e18` was skipped by the check.

**Third and last setting, with a deviation from the rule of 17:19.** That rule allowed changes of the number of epochs and of the learning rate only. The third setting changes the batches instead: `--pools=16 --per=1` (16 pairs from 16 different references, each with its own crop window: the usual random batches), `--epochs=18`, all else as before; tag `tq-usual-r18`. Reason: the result of stdp above, which was not known when the rule was written, and which names the batches as a handicap of about .02 for the usual loss. The deviation favours the baseline, not the proposed loss. A trial of 2 steps on the CPU showed that the code runs with one version per pool.
- If `tq-usual-r18` is within .020 of .8945 the baseline is settled. In either case the three tries are then used up, the remaining gap is reported, and the loss inside pools is run once as `tq-within-e18` (batches of 4 x 4, which that loss needs; 18 epochs; all else equal). The reading of P3b (+.02 / −.01 on KADID-10k in pair mode) is applied against the **better** of the usual-loss runs with 18 epochs (`tq-usual-e18`, `tq-usual-r18`).
- Not tried, and named as open: MSE alone in place of smooth L1 plus the correlation term, 32-bit floats in the backbone during training, all 200 references, more than 18 epochs. Whatever gap to the public weights remains is a gap of our training pipeline for this architecture and is reported as such; the anchored public weights (P3a) do not depend on it.

**Order:** the three mixed pilots (first one running), `tq-usual-r18`, `tq-within-e18`, E12.

### 2026-12-24 01:10 — Results of the three mixed pilots (each run once; readings as fixed on 23 December)

Training on 65 KADID-10k references (absolute) and 157 PIPAL references (pool-relative), 2 epochs, seed 0. Development targets: 16 KADID-10k references of split 0 (2,000 rows) and the 40 held-out PIPAL references. SROCC; `results/exp/poolfr/score_mx-*_*.json`.

| run | KADID-10k pair | KADID-10k inside a reference | KADID-10k predicted against rated pool means | PIPAL pair | PIPAL pool | PIPAL inside a reference |
|---|---|---|---|---|---|---|
| `mx-usual-a0` (usual loss) | .9571 | .9673 | +.056 | .8099 | .8217 | .8119 |
| `mx-split-a0` (split loss) | .9613 | .9663 | +.548 | .7558 | .8262 | .8179 |
| `mx-split-a1` (split loss, anchor: the approved design) | .9595 | .9655 | +.469 | .7590 | .8240 | .8159 |

- **Go for the large runs:** `mx-split-a1` is not below `mx-usual-a0` on KADID-10k in pair mode (+.0024) nor on PIPAL in pool mode (+.0023). The condition (not more than .010 below) holds.
- **Anchor:** `mx-split-a1` is .0018 below `mx-split-a0` on KADID-10k; inside the .005 fixed in advance, so the anchor stays in the main model. In this pilot it brings no gain of its own (the differences of all three runs on KADID-10k are within .005, one seed).
- **Predictions:** all three held. PIPAL in pair mode: usual .8099 above split .7558/.7590 (the usual loss also fits the equal pool means; the split loss leaves the level of a PIPAL pool free, and in pair mode on PIPAL that level counts against it). PIPAL in pool mode: within .005. KADID-10k: within .010.
- **Level check, the clearest difference:** on the KADID-10k development references the predicted pool means follow the rated ones with +.55 / +.47 under the split loss and +.06 under the usual loss, with the same data and batches. In joint training the usual loss on the PIPAL part flattens the levels that the KADID-10k part teaches; the split loss keeps them. On these 16 references this is worth little in SROCC (+.002 to +.004), because ordering inside a reference dominates there. Whether it is worth more on other databases is what the final test F2 has to show; as stated before the run, no choice between the losses is made from these pilots.

### 2026-12-24 06:43 — P3b: third baseline setting; the run with the loss inside pools was broken off by a drive fault and is started again

**Third setting** (`tq-usual-r18`: usual loss, random batches of 16 pairs from 16 references, 18 epochs, 3.5 hours). KADID-10k, pair mode: **.8397** (PLCC .8507), pool mode .8606, inside a reference .8745, predicted against rated pool means −.207; anchored form from the same weights .8573 (+.018; fifth model in which the untrained anchor gains). Held-out PIPAL: pair .8189, pool .8287, inside .8208.
- Random batches did **not** help this architecture: .010 below `tq-usual-e18` (.8501, batches of whole pools). What stdp showed for the ConvNeXt-T network of P1 (−.019 for batches of whole pools) does not carry over to the TOPIQ network; one seed each, so neither difference is established.
- The three tries are used up. Best baseline with the usual loss in our pipeline: `tq-usual-e18`, **.8501, .044 below the public weights (.8945)**. The baseline is not settled, and this is reported: our pipeline does not reproduce the authors' training of this architecture. The open differences are those named in the entry before (MSE alone, 32-bit floats, 200 references, more epochs and early stopping on their validation set).
- As fixed, the loss inside pools is run once (`tq-within-e18`) and read against .8501.

**Broken run.** `tq-within-e18` was started at 04:56 and ended at 06:41 with an error after step 11,000 of 20,484. Cause, from the Windows system log: the external USB drive that holds the project (D:) dropped out for about ten seconds at 06:41:37 ("delayed write failed", then "volume D: is healthy"). No weights and no predictions of this run exist; nothing of it was scored. The design record has the hash noted after the last entry, and the repository passes its connectivity check. The run is started again with the same command (job `tq_within18c`); this is a restart of a run without a result, not a repetition.

### 2026-12-24 12:09 — P3b: second break of the run with the loss inside pools; the training code now saves its state after every epoch

`tq-within-e18`, started again at 09:03, ended at 12:05 after step 15,000 of 20,484 with a memory error of the laptop (numpy could not allocate 2.3 MiB; main memory and page file were used up; the cause outside this process is not known). Again no weights, no predictions, nothing scored.
Change of `code/poolfr.py`, made because of this and for the rented machine: after every full epoch the state (weights, moving average, optimiser, schedule, both random generators) is written to `results/ckpt/poolfr/<tag>.resume`; a run started again with the same settings goes on from there, and the run file notes it (`resumed`). The file is removed when the run is complete. Checked on the CPU: a trial stopped after epoch 2 of 3 went on at step 6 and finished. A run that goes on is not bit-identical to an unbroken one (the order of the batches is the same; GPU arithmetic is not reproducible to the last bit in either case).
The run is started a third time (job `tq_within18d`), now from the beginning with saving, and with up to four attempts that go on from the saved state. Command, settings and reading are unchanged.

### 2026-12-24 16:23 — Result of P3b (run once; third start, unbroken, 3.9 hours)

TOPIQ-FR architecture, PIPAL, 18 epochs, seed 0; SROCC; `results/exp/poolfr/score_tq-*-e18_*.json`.

| run | KADID-10k pair, s(D,R) | KADID-10k pair, s(D,R) − s(R,R) | KADID-10k pool mode | KADID-10k inside a reference | predicted against rated pool means (plain / anchored) | PIPAL held out: pair / pool / inside |
|---|---|---|---|---|---|---|
| `tq-usual-e18` (usual loss) | .8501 | .8676 | .8718 | .8832 | −.243 / −.063 | .8148 / .8246 / .8159 |
| `tq-within-e18` (loss inside pools) | **.8151** | **.8928** | .8963 | .9057 | −.019 / +.034 | .6180 / .8299 / .8218 |
| public weights (their authors' training) | .8945 | .9194 | .9173 | .9275 | −.02 / +.366 | — |

**Main number, read by the rule fixed on 23 December 17:19:** `tq-within` minus the better usual-loss run, KADID-10k, pair mode, both without the anchor: .8151 − .8501 = **−.035**. That is below −.01: by the rule, the loss inside pools does **not** carry over to this architecture in the form that was registered (score s(D, R), no anchor). This is the result of P3b and it is reported as such.

**Side numbers, as named in advance (untrained anchor, pool mode, level check), and what they show.**
- Inside a KADID-10k reference the loss inside pools is better by +.022 (.9057 against .8832), and in pool mode by +.025. The loss is not what fails; the level of the plain score is. With the loss inside pools nothing trains the part of s(D, R) that depends on the reference alone, and in this architecture (cross-attention over features of both images, 12.5 M new parameters) that untrained part is large: the plain score loses .09 against the same weights in pool mode. On the held-out PIPAL references the same is seen (pair .6180, pool .8299).
- The anchor removes most of it: s(D, R) − s(R, R) gives .8928, +.078 over the plain form of the same weights (sixth model in which the untrained anchor gains; by the reading of P1c the model is reported with it). Anchored against anchored, the loss inside pools is +.025 above the usual loss (.8928 against .8676), and +.043 above the usual loss in its plain form. **These two differences were not the registered main number** and are not presented as a passed test. They are the hypothesis of the final test F1.
- In the ConvNeXt-T network of P1 the plain form did not show this (plain .8590/.8645 against .8383): its score is built from differences of features, so the reference-only part is small by construction. The registered form of P3b did not allow for an architecture without that property. That is a fault of the pilot's design, found by the pilot.
- Against the public weights: the anchored `tq-within-e18` (.8928) is at the level of the unanchored public weights (.8945) and .027 below the anchored public weights (.9194). Our training of this architecture stays weaker than its authors' (baseline gap .044), in both arms.

**Consequences for the design (fixed here, before any further run).**
1. For a model trained with the loss inside pools (alone, or on the pool-relative part of joint training) the score is defined as q = s(D, R) − s(R, R). The anchor is part of the model, not an option; a plain s(D, R) of such a model has an untrained level and is not a meaningful score.
2. The final test F1 compares, for each architecture, usual loss against loss inside pools, each in the form its design prescribes (usual: s(D, R), as published models are used; inside pools: anchored), and reports the anchored form of the usual loss beside it, three seeds. Its protocol is still to be written before any scoring of LIVE, CSIQ or TID2013.
3. Open question for a further pilot (to be fixed in its own entry before it is run): training **with** the anchor in the loss (`--anchor=1`) on PIPAL alone changes nothing (s(R, R) cancels inside a pool); a term that trains the level of s(R, R) is only present in joint training with an absolute database. So the PIPAL-only arm relies on the untrained anchor, the mixed arm trains it.

### 2027-01-01 — Protocol of the final tests F1 and F2, fixed before any training run of them and before any PIPAL-trained model of `code/poolfr.py` is scored on LIVE, CSIQ or TID2013

**State.** Up to this entry no model trained on PIPAL (alone or jointly) by `code/poolfr.py`, and no run adopted by it, has been scored on LIVE, CSIQ or TID2013 (`results/exp/poolfr/scorings.log` holds KADID-10k and PIPAL only). Known beforehand, from the stored frozen feature and not from this code: the public TOPIQ-FR PIPAL weights in plain form give LIVE .9432, CSIQ .9075, TID2013 .8198 (pair mode). The anchored form of these weights has not been looked at on these three databases. VCL@FER and LIVE Multiply Distorted are not used here and stay untouched for these models.

**Machine.** All runs are made on one NVIDIA A100 (40 GB) in one software environment (`requirements.txt`; torch 2.7.1, CUDA 11.8), by `code/server/run_final.sh`. Nothing is taken over from the pilots on the laptop. Seed 0 was used for development; the final tests use **seeds 1, 2 and 3**.

**Training data.** PIPAL: all public training references except A0028, A0218 (also in KADID-10k) and A0165 (also in CSIQ), 197 references, pool-relative, none held out. KADID-10k: all 81 references, absolute.

**F1: trained on PIPAL alone.** Settings are those of the pilots, no further tuning.

| arm | network | loss | batch (references x versions) | other settings | score |
|---|---|---|---|---|---|
| `f1-tq-usual` | TOPIQ-FR architecture | usual | 4 x 4 (better than 16 x 1 in the pilots) | 18 epochs, crop 224, lr 1e-4 / 1e-4, wd 1e-5 | s(D, R) |
| `f1-tq-within` | the same | inside pools | 4 x 4 | the same | s(D, R) − s(R, R) |
| `f1-cx-usual` | ConvNeXt-T network | usual | 8 x 1 (random batches; 2 x 4 cost this loss .019 in the pilots) | 2 epochs, crop 256, default rates | s(D, R) |
| `f1-cx-within` | the same | inside pools | 2 x 4 | the same | s(D, R) − s(R, R) |
| `f1-public` | public TOPIQ-FR PIPAL weights, not trained by us | — | — | — | both forms |

**F2: joint training, ConvNeXt-T network,** crop 256, default rates.

| arm | data | loss | batch | epochs | score |
|---|---|---|---|---|---|
| `f2-split` | KADID-10k absolute + PIPAL pool-relative | split, anchor trained (the approved design) | 2 x 4 | 2 | s(D, R) − s(R, R) |
| `f2-usual` | the same | usual | 8 x 1 | 2 | s(D, R) |
| `f2-usualp` | the same | usual | 2 x 4 | 2 | s(D, R) |
| `f2-kadid` | KADID-10k alone | usual | 8 x 1 | 6 (about as many steps as the joint runs) | s(D, R) |

**Targets.** LIVE and CSIQ in pair mode (primary). TID2013 in pair mode and in pool mode, and KADID-10k for F1 (a development target, marked as such), are secondary.

**Primary comparisons (four).** The statistic is the difference in SROCC, mean over the three seeds and over LIVE and CSIQ:
- H1: `f1-tq-within` minus `f1-tq-usual`.
- H2: `f1-cx-within` minus `f1-cx-usual`.
- H3: `f1-public` anchored minus plain (one set of weights, no seeds).
- H4: `f2-split` minus `f2-usual`.
Confidence interval and two-sided p value: bootstrap over whole references, drawn separately in each database, the same draw for both arms and all seeds, 5,000 draws, generator seed 0. Holm correction over the four. A comparison is **passed** if the difference is positive, its corrected p is below .05, and the difference is not below −.005 on either database alone. Everything else is reported as not passed, with its numbers. The bootstrap treats references as the sample; the spread over seeds is reported next to it (three seeds do not support a test of their own).

**What H1, H2 and H4 do and do not show.** They compare two complete designs (loss, form of the score and, for the ConvNeXt-T network, batches). To separate the parts, both forms of the score are reported for every arm; the difference between the losses with both arms anchored is a secondary number.

**Other secondary numbers.** PLCC after the logistic mapping; SROCC inside a reference; correlation of predicted and rated pool means; `f2-split` against `f2-kadid` and against `f2-usualp`; comparison with the best published values that we verified (PIPAL to LIVE .941, CSIQ .925, TID2013 .838, KADID-10k .895; KADID-10k to LIVE .977, CSIQ .970, TID2013 .921). A model is called above a published value only if its mean over the seeds is above it; no test is possible against a printed number. For `f1-public` the values are also given without CSIQ `aerial_city` and KADID-10k I38 and I71, whose photographs were in the training data of its authors.

**Predictions written now.** H1, H2 and H3 positive. H1 larger than H2, because the plain score of the TOPIQ architecture carries a larger part that depends on the reference alone. H4 small (below .01) and possibly not passed: in the pilot the split loss repaired the levels of KADID-10k but gained only .002 to .004 in SROCC. On TID2013 pool mode gives the same value for both forms of one set of weights (they differ by a constant inside a pool), and is above pair mode for every arm.

**Rules.** (1) No rating of LIVE, CSIQ or TID2013 is used before all 24 training runs and all predictions are complete; `code/final_tests.py` refuses otherwise and then scores everything once. (2) A run that breaks off goes on from its last saved epoch. A run is repeated from the start only if it has no usable state; it is never repeated because of its result. (3) A run whose loss becomes non-finite is reported as failed; its comparison is then made with the remaining seeds of both arms, and that is stated. (4) A short timing run (prefix `dry-`) tries out the commands; it is not scored. (5) Changes after this entry are listed here with their reason and time.

### 2027-01-01 — Results of the final tests F1 and F2 (scored once, 14:03 UTC, by `code/final_tests.py` at commit 5c20c63)

**Runs.** All 24 training runs and the public weights are complete; code, settings and protocol were not changed after the entry above. No logged loss was non-finite. One run (`f1-tq-within-s2`) failed at its start because jobs of other users filled the GPU (three attempts, 10:58 to 11:00 UTC, out of memory, no step logged, no saved state). It was started again from the beginning at 13:31 UTC under rule 2, before anything was scored, and is complete. Files: `results/exp/poolfr/final_tests.json`, scores `f1-*`, `f2-*`; logs in `results/logs/a100`. All 64 rows of correlations were computed again on another machine from the stored scores: identical. The intervals and p values were not computed a second time.

**Primary comparisons** (difference in SROCC, mean over seeds and over LIVE and CSIQ; the smallest p that 5,000 draws allow is .0004):

| | comparison | difference [95% interval] | LIVE | CSIQ | p (Holm) | |
|---|---|---|---|---|---|---|
| H1 | `f1-tq-within` anchored − `f1-tq-usual` plain | +.0167 [.0075, .0243] | +.0130 | +.0203 | .0016 | passed |
| H2 | `f1-cx-within` anchored − `f1-cx-usual` plain | +.0320 [.0226, .0397] | +.0151 | +.0490 | .0016 | passed |
| H3 | `f1-public` anchored − plain | +.0277 [.0186, .0359] | +.0097 | +.0457 | .0016 | passed |
| H4 | `f2-split` anchored − `f2-usual` plain | +.0173 [.0120, .0219] | +.0052 | +.0293 | .0016 | passed |

**Which part of the design gives the gain** (secondary; p not corrected). H1, H2 and H4 are sums of the two lines; no test was registered for the first line.

| | TOPIQ, PIPAL | ConvNeXt-T, PIPAL | ConvNeXt-T, joint |
|---|---|---|---|
| anchored instead of plain score, same usual-loss weights | +.0216 | +.0277 | +.0109 |
| loss (and batches, for ConvNeXt-T), both arms anchored | −.0049 [−.0093, −.0005], p .029 | +.0044 [.0018, .0072], p .0012 | +.0063 [.0035, .0089], p .0008 |

**SROCC in the prescribed form** (pair mode, mean of three seeds; TID2013 also in pool mode):

| arm | LIVE | CSIQ | TID2013 pair / pool | KADID-10k |
|---|---|---|---|---|
| `f1-tq-usual` plain | .9147 | .8835 | .7700 / .8382 | .8463 |
| `f1-tq-within` anchored | .9277 | .9038 | .8588 / .8893 | .8928 |
| `f1-cx-usual` plain | .9270 | .8875 | .7733 / .8302 | .8134 |
| `f1-cx-within` anchored | .9420 | .9365 | .8480 / .8646 | .8815 |
| `f1-public` plain | .9429 | .9068 | .8195 / .8815 | .8945 |
| `f1-public` anchored | .9527 | .9525 | .8615 / .8815 | .9194 |
| published, PIPAL-trained | .941 | .925 | .838 | .895 |
| `f2-split` anchored | .9576 | .9526 | .9043 / .9305 | |
| `f2-usual` plain | .9525 | .9232 | .8851 / .9280 | |
| `f2-usualp` plain | .9524 | .9327 | .8853 / .9245 | |
| `f2-kadid` plain | .9719 | .9677 | .9198 / .9389 | |
| published, KADID-10k-trained | .977 | .970 | .921 | |

Without the shared photographs the public weights give CSIQ .9066 plain and .9535 anchored, KADID-10k .8938 and .9191. `f2-split` against `f2-kadid`: −.0147 [−.0182, −.0113], p .0004. `f2-split` against `f2-usualp`: +.0126 [.0078, .0167], p .0004.

**Reading.**
1. Subtracting the score of the reference against itself is the main source of the gain on LIVE and CSIQ. It needs no training, and it works on weights that we did not train (H3). It raises SROCC on LIVE and CSIQ for every PIPAL-trained and every jointly trained arm. For the network trained on KADID-10k alone it changes nothing on LIVE, +.0024 on CSIQ and −.0011 on TID2013: the benefit belongs to training on pool-relative ratings.
2. The loss inside pools is not supported as a general improvement on LIVE and CSIQ: small gain for ConvNeXt-T (where the batches differ too), small loss for TOPIQ. On TID2013 and KADID-10k it is higher with both arms anchored (TOPIQ .8588 against .8131 and .8928 against .8708; ConvNeXt-T .8480 against .8079 and .8815 against .8530), without a registered test; KADID-10k was a development target.
3. Joint training on KADID-10k and PIPAL is worse than KADID-10k alone on all three targets, also with the split loss. The split loss repairs part of the damage and does not make PIPAL useful. The joint design is not a route to the best result. The joint runs had about as many steps as the KADID-10k runs; whether a longer schedule changes this was not tested.
4. Against published values: trained on PIPAL, the public TOPIQ weights with the anchored score are above the best verified value on all four databases; `f1-cx-within` is above on LIVE, CSIQ and TID2013 and below on KADID-10k; `f1-tq-within` is above on TID2013 only. `f2-kadid` and `f2-split` are below the published KADID-10k-trained values on all three. No test is possible against printed numbers.

**Predictions checked.** Right: H1, H2, H3 positive; pool mode above pair mode on TID2013 for every arm. Wrong: H1 larger than H2 (.0167 against .0320); H4 below .01 and possibly not passed (.0173, passed). The pilot on KADID-10k did not show how much the anchor gives on CSIQ.

### 2027-01-01 — Protocol of the final test F3 (feature model), fixed before any feature model fitted on PIPAL is scored on LIVE, CSIQ or TID2013

**State.** The plan of 23 December names F3 as "the feature model in the Mundlak form with the in-context regressor" (claim C4). Known: on KADID-10k (development target, pair mode) ExtraTrees with 57 frozen features .9055 usual, .9258 Mundlak, .9264 centred; ridge .8915, .9008, .8991. The in-context regressor has not been fitted on PIPAL before. No feature model fitted on PIPAL has been scored on LIVE, CSIQ or TID2013. F1 and F2 have been scored on these databases with networks; their results (entry above) are known while this is written. VCL@FER and LIVE Multiply Distorted stay untouched.

**Data.** Training: PIPAL, 197 references (without A0028, A0218, A0165), all rows. Targets: LIVE and CSIQ (pair mode), TID2013 (pair mode and with the own pool), KADID-10k (development target, reported as such). Features: those of the earlier feature models, computed before and stored without ratings in `results/exp/poolfr/features.npz`; every feature trained on ratings of PIPAL or KADID-10k is left out.

**Forms** (x: features of a pair, m: mean of x over the pool, m0: mean of m over the training pools, y: rating). usual: f(x) fitted to y. Mundlak: f(x, m) fitted to y; pair mode uses m0 in place of m for every test pair, so one pair is enough; own-pool mode uses the mean of the target pool. Centred: f(x − m) fitted to y minus its pool mean; pair mode f(x − m0).

**Regressors.** TabPFN v2 (tabpfn 2.1.0), frozen, training rows as context: main regressor. ExtraTrees (300 trees, minimum leaf 3, a third of the features): comparison. Random states 1, 2, 3; the SROCC is averaged over them, as in F1.

**One setting, chosen on KADID-10k before anything else is predicted.** Features 57 or 118 x context rows per ensemble member 2,500 (16 members) or 10,000 (8 members), random state 0. Taken is the setting with the highest mean SROCC of the usual and the Mundlak form together, so that the choice does not favour one form; the same setting serves every TabPFN arm, and its feature set serves the trees. A setting that does not fit into the free GPU memory after three tries at different times is left out, and that is reported. In addition every arm is fitted on the 11 classical metrics alone.

**Primary comparisons (three, Holm correction), TabPFN.** Statistic, bootstrap (whole references, 5,000 draws, seed 0) and the rule for "passed" as in F1/F2.
- G1: Mundlak minus usual, pair mode, mean of LIVE and CSIQ.
- G2: Mundlak minus usual, pair mode, TID2013.
- G3: TID2013 with the own pool: Mundlak with the mean of the target pool minus the usual form, the pool mean of the scores removed from both. Both sides use the same information (the pool, no rating), so this tests whether knowing the pool at the level of the features adds to the simple removal of the pool mean of the scores.

**Secondary** (uncorrected): the same comparisons for the centred form, for the trees and for the classical metrics alone; own pool against average pool on LIVE and CSIQ; PLCC, SROCC inside a reference, predicted against rated pool means; the values next to the best verified published ones for PIPAL-trained models (LIVE .941, CSIQ .925, TID2013 .838, KADID-10k .895) and next to the networks of F1. Above a published value means: the mean over the random states is above it; no test is possible.

**Predictions written now.** G1 and G2 positive. G3 between −.01 and +.01 and not passed (pilot P2: copies of the features relative to the pool did no more than the removal of the pool mean). The gain with the classical metrics alone is larger than with all features. Own pool instead of average pool lowers the SROCC on LIVE and CSIQ.

**Rules.** No rating of LIVE, CSIQ or TID2013 is read before all arms are complete; `code/feature_model.py score` refuses otherwise and scores once. An arm is not fitted again because of its result. What is found is reported whatever it is; if G1 and G2 are not passed, claim C4 is dropped.

### 2027-01-01 — Protocol of the final measurement F4 (pool effect for all metrics, claim C1), fixed before it is run

**What is known beforehand, so that nothing is presented as new.** F4 is mainly a measurement. The change after removal of the pool mean was already printed on 23 December for 15 of the 20 metrics below on TID2013, LIVE and CSIQ (E22b), and looked at for some of them on the PIPAL training set (mean of the 20 best features +.057). Not looked at so far: the five metrics VIF, LPIPS+ (VGG), ST-LPIPS, DeepDC and MS-SWD on any database, and the change of every single metric on KADID-10k. Only the numbers marked "not seen before" can count as a test. The F3 results are not known while this is written.

**Databases.** Pool-relative by their rating procedure: TID2013 (25 references), PIPAL training part (198 references). Absolute: LIVE, CSIQ, KADID-10k. PIPAL and KADID-10k ratings were used for training or development of our models; the metrics below have not seen them, apart from the four named.

**Metrics** (published directions, fixed in `code/pool_effect.py`; a check without ratings shows that they agree with each other on PIPAL). 13 classical: PSNR, SSIM, MS-SSIM, IW-SSIM, VIFp, VIF, FSIM, GMSD, VSI, MDSI, HaarPSI, NLPD, DSS. Seven learned without ratings of these five databases: LPIPS (AlexNet, VGG), LPIPS+ (VGG), ST-LPIPS, PieAPP, DeepDC, MS-SWD. Shown but not part of any mean: DISTS, WaDIQaM and TOPIQ trained on KADID-10k (not on KADID-10k itself), TOPIQ trained on PIPAL (not on PIPAL itself). The values of five metrics on KADID-10k do not exist yet and are computed on the server; the server must reproduce the stored values of 100 CSIQ pairs (SROCC above .999 for each metric).
Trained models, as a table without tests: all arms of F1, F2 and F3 and the five heads trained on KADID-10k (targets TID2013, LIVE, CSIQ; PIPAL-trained arms also KADID-10k). The stored PIPAL predictions of the KADID-10k-trained heads belong to experiment E12, have not been scored, and are not touched here.

**Numbers per metric and database.** Pooled SROCC of the scores (pair mode); the same after the pool mean of the scores is removed; their difference, called the change; mean SROCC inside a reference; share of the variance of the scores that lies between pools, and the same share for the ratings; pooled PLCC without a mapping, next to the value that the identity of 23 December gives (PLCC inside the pools x sqrt(1 − share)).

**Test.** Mean change over the 20 metrics in one database; 95 % interval and two-sided p from 5,000 draws of whole references (seed 0; the metrics are fixed, not sampled). Predicted signs: TID2013 and PIPAL positive, LIVE and CSIQ negative; Holm correction over these four. For KADID-10k no sign is predicted: its ratings are absolute, but only about 1.4 % of their variance lies between pools, and every pool holds the same distortions, so the pool means of the scores may be mostly effects of the image content. The same means for the classical, the learned and the "not seen before" metrics are given next to it.

**Matched control.** On the three absolute databases the ratings are made pool-relative by removing their pool means, and the change is computed again with the same images and the same scores. Prediction: the mean change becomes larger on all three and positive on all three. The direction follows almost by construction; the number shows how large the effect of the rating procedure alone is.

**Order of the metrics.** Kendall correlation between the order of the 20 metrics in pair mode and after the removal, number of metric pairs that change places, best metric in both. No prediction.

**Reading, fixed now.** If TID2013 and PIPAL are positive and LIVE and CSIQ negative (Holm p < .05), C1 is stated with these numbers. If KADID-10k turns out positive, the paper must say that the removal can also help on a database with absolute ratings, when the levels of the scores are mostly content and the rated levels differ little; the rule of C2 (remove the pool mean only for pool-relative ratings) is then a matter of what the ratings mean and not of what raises the correlation. Metrics with a negative change on TID2013 are named.

**Left out.** The external check with the re-scaled TID2013 scores (Mikhailiuk et al.) needs a file that the owner has not yet released for download; it is not part of this run. VCL@FER and LIVE Multiply Distorted are not used.

**Rules.** Run once, by `code/server/run_features.sh f4`, after F3 has been scored; nothing is changed after a result is seen.

### 2027-01-01 — Results of the final test F3 (scored once, by `code/feature_model.py` at commit 72f5bf0)

**Runs.** All 8 fits of the setting and all 36 final fits went through at the first try. Files: `results/exp/poolfr/f3_dev.json`, `f3_scores.npz`, `f3_tests.json`; logs `results/logs/a100/f3*.log`. All 80 rows of correlations were computed again on another machine from the stored scores: identical; intervals and p values were not computed a second time.

**Setting.** KADID-10k, state 0, usual / Mundlak: 57 features with 2,500 rows .8804 / .9195 (taken); 57 with 10,000 .8524 / .9124; 118 with 2,500 .8604 / .8983; 118 with 10,000 .8505 / .8841.

**Primary comparisons, TabPFN** (the smallest p that 5,000 draws allow is .0004):

| | comparison | difference [95% interval] | p (Holm) | |
|---|---|---|---|---|
| G1 | Mundlak − usual, pair mode, LIVE and CSIQ | +.0200 [.0128, .0272]; LIVE +.0130, CSIQ +.0270 | .0012 | passed |
| G2 | Mundlak − usual, pair mode, TID2013 | +.0304 [.0194, .0409] | .0012 | passed |
| G3 | TID2013, own pool, Mundlak − usual, pool mean of the scores removed from both | +.0302 [.0235, .0370] | .0012 | passed |

**SROCC, pair mode** (mean of three random states):

| model | LIVE | CSIQ | TID2013 | KADID-10k (development) |
|---|---|---|---|---|
| TabPFN, 57 features: usual / Mundlak / centred | .9402 / .9532 / .9545 | .8961 / .9231 / .9330 | .8601 / .8906 / .8940 | .8759 / .9159 / .9215 |
| trees, 57 features | .9459 / .9576 / .9608 | .9053 / .9435 / .9534 | .8730 / .8957 / .8832 | .9048 / .9254 / .9265 |
| TabPFN, 11 classical metrics | .9096 / .9403 / .9500 | .8698 / .9392 / .9472 | .7704 / .8361 / .8645 | .7960 / .8818 / .8821 |
| trees, 11 classical metrics | .9310 / .9575 / .9594 | .8199 / .9530 / .9587 | .7538 / .8686 / .8683 | .7968 / .9022 / .9001 |
| own pool, 57 features, Mundlak: TabPFN / trees | .9552 / .9517 | .9204 / .9511 | .9223 / .9158 | .9294 / .9230 |
| published, PIPAL-trained | .941 | .925 | .838 | .895 |

**Secondary** (uncorrected, p .0004 unless given). Centred − usual, TabPFN: LIVE and CSIQ +.0256 [.0185, .0331], TID2013 +.0338 [.0211, .0459]. Trees, Mundlak − usual: +.0250 [.0195, .0304] and +.0227 [.0165, .0293]. Classical metrics alone, Mundlak − usual: TabPFN +.0501 [.0404, .0603] and +.0657 [.0506, .0792]; trees +.0798 [.0643, .0974] and +.1148 [.0971, .1317]. Own pool instead of average pool, LIVE and CSIQ: −.0003 [−.0087, .0079], p .99.

**Predictions checked.** Right: G1 and G2 positive; the gain with the classical metrics alone is larger. Wrong: G3 was expected inside ±.01 and not passed (+.0302, passed). Not confirmed: that the own pool lowers LIVE and CSIQ (no change on average). P2 had compared models fitted on TID2013 itself; for a model that comes from another database the pool-aware fit also improves the order inside a pool (TID2013, inside: .9228 against .8921).

**Reading.**
1. Claim C4 is kept in this form: a fit that separates the pool from the image transfers better from PIPAL than the usual fit, for both regressors, for both feature sets, on all four targets and for the Mundlak and the centred form alike, with one pair per call at test time.
2. The gain belongs to the form of the fit and not to the in-context regressor. In pair mode with 57 features the trees are above TabPFN in the usual and in the Mundlak form on all four databases (no test registered). The paper must not present TabPFN as the reason. The centred form is at least as good as the Mundlak form in most cells; it was secondary and is reported as such.
3. Against published values: TabPFN Mundlak is above on LIVE, TID2013 and KADID-10k and below on CSIQ; the trees in the Mundlak form are above on all four. This describes secondary arms of one experiment and is not a selected winner.
4. A limit that has to stand next to every such sentence: metrics without any training are already higher on two of the targets. HaarPSI has .9683 on LIVE and .9603 on CSIQ, above every PIPAL-trained model of F1 and F3 and above the published values; on TID2013 VSI has .8949, level with the best of them in pair mode. "Above the published PIPAL-trained models" is therefore not "the best metric" on LIVE and CSIQ.

### 2027-01-01 — Protocol of the final test F5 (replication on a second pool-relative training database and a second published network), fixed before any run

**Why.** F1 and F3 rest on one pool-relative training database (PIPAL), and the anchor on weights of others was tested on one network (TOPIQ). A claim about pool-relative ratings needs a second database of that kind and a second network. The owner asked on 1 January to go on with experiments while the evidence for the paper can be made stronger. Nothing is tuned here: settings are those of F1 and F3, only the number of epochs is set so that the smaller database gets a similar number of steps.

**State.** Known while this is written: results of F1, F2, F3; not known: F4. No network of `code/poolfr.py` and no feature model in a pool-aware form has been trained on TID2013 and scored on another database. AHIQ has not been scored by us on any of the four databases. The public TOPIQ weights trained on KADID-10k are known in the plain form (feature `kad_topiq`), not in the anchored one. KADID-10k was a development target for PIPAL-trained models; for models trained on TID2013 it is new.

**Training data.** TID2013, all 25 references, 3,000 rows, pool-relative. Targets CSIQ and KADID-10k in pair mode (no shared photographs found earlier). LIVE is left out because it shares Kodak photographs with TID2013. VCL@FER and LIVE Multiply Distorted stay untouched.

**Arms.**
- Networks, seeds 1, 2, 3: `f5-tq-usual` (plain), `f5-tq-within` (anchored): TOPIQ-FR architecture, 4 x 4, 60 epochs (about 11,000 steps), otherwise as in F1. `f5-cx-usual` (8 x 1, plain), `f5-cx-within` (2 x 4, anchored): ConvNeXt-T network, 15 epochs (about 5,600 steps), otherwise as in F1.
- AHIQ (public weights trained on PIPAL, pyiqa, its own 20 crops, the same for both images): s(D, R) and s(D, R) − s(R, R), on LIVE, CSIQ, TID2013 and KADID-10k.
- Control: public TOPIQ-FR weights trained on KADID-10k (absolute ratings), both forms, on LIVE, CSIQ and TID2013.
- Feature models fitted on TID2013: usual, Mundlak, centred; trees and TabPFN in the setting of F3; 57 features and the 11 classical metrics; random states 1, 2, 3; pair mode.

**Primary comparisons (four, Holm).** Statistic, bootstrap and the rule for "passed" as in F1.
- J1: `f5-tq-within` anchored minus `f5-tq-usual` plain, mean of CSIQ and KADID-10k.
- J2: `f5-cx-within` anchored minus `f5-cx-usual` plain, the same targets.
- J3: AHIQ anchored minus plain, mean of LIVE and CSIQ.
- J4: trees, 57 features, Mundlak minus usual, mean of CSIQ and KADID-10k. The trees are taken because F3 showed them above TabPFN; this choice is a consequence of F3 and is written here before F5.

**Secondary** (uncorrected): the anchor and the loss separately, as in F1; AHIQ on TID2013 and KADID-10k; all other feature arms; the control. SROCC, PLCC, SROCC inside a reference, predicted against rated pool means for every arm.

**Predictions written now.** J1 to J4 positive. Control: the anchor changes the KADID-10k-trained network by less than .005 on the mean of LIVE and CSIQ; if it gains more than .010 there, the explanation by pool-relative training ratings is wrong or incomplete, and the paper must say so.

**Reading, fixed now.** A claim is called replicated if its comparison is passed: the complete design by J1 and J2, the anchor on published weights by J3, the pool-aware fit by J4. What is not passed is reported in the same table, and the claim is then limited to PIPAL or to TOPIQ.

**Rules.** As in F1: one scoring after everything is complete (`code/replication.py score`), no repetition because of a result, technical repetitions are named.

### 2027-01-01 — F4, technical change before the run: VIF of one KADID-10k reference

The preparation of F4 stopped at a check: VIF (pyiqa) is not a number for the 125 versions of KADID-10k reference I23. Cause, found on the server: a quadratic form that cannot be negative comes out slightly negative in 32-bit arithmetic for one band of this reference, and a logarithm of a negative number follows. None of the other 80 references has such a value. Change: for these 125 pairs the quadratic form is limited to 0 from below; all other values stay as they are, and 20 of them, computed again with the limit, have to agree with the stored ones. No rating was used in the search for the cause or for the choice of the remedy, and F4 has not been run. The comparison of the server with the laptop on 100 CSIQ pairs gave SROCC above .9999 for all five metrics.

### 2027-01-01 — Protocol of the external check F6 (the same TID2013 images with ratings that can be compared across references), fixed before the rating file is opened

**Data.** `tid2013_crosscontent_scaled.zip` (308,744 bytes, MD5 0c3429f442869a98d5744173691fc15b), DOI 10.17863/CAM.21517, CC BY 4.0, Mikhailiuk, Pérez-Ortiz and Mantiuk (QoMEX 2018); download approved by the owner on 1 January. Read so far: the README and the list of files, not the scores. The file gives a JOD value for each of the 3,000 distorted images of TID2013, from the original votes together with 15,000 new judgements (540 pairs across contents, 140 pairs with the reference, 20 pairs within a content); the reference image has the value 0. So images, distortions and most votes are those of TID2013, and the main difference is that the pools have levels that were measured. Known from the literature (QoMEX 2018): SROCC between the two scales .9407. Not known to us: the spread of the pool levels on the JOD scale and any correlation of a metric or model with it. The results of F4 and F5 are not known while this is written.

**Questions.** (1) Is the gain from removing the pool mean of the scores on TID2013 a consequence of the rating scale? Then it must become smaller when the same images are rated on a scale with levels. (2) Do the gains of the anchored score and of the pool-aware fit in pair mode hold on TID2013 when the levels of the pools are measured?

**Predictors.** The 20 metrics of F4 (same directions), and the stored scores of F1, F2, F3 and of the five heads trained on KADID-10k. Nothing is fitted.

**Primary comparisons (four, Holm).** SROCC on all 3,000 images; bootstrap over the 25 references, 5,000 draws, seed 0, the same draws for both scales.
- K1: mean over the 20 metrics of (change on JOD minus change on the original ratings), where change is SROCC after the pool mean of the scores is removed minus SROCC in pair mode. Predicted: negative.
- K2: public TOPIQ weights trained on PIPAL, anchored minus plain, pair mode, JOD. Predicted: positive.
- K3: `f1-cx-within` anchored minus `f1-cx-usual` plain, pair mode, JOD. Predicted: positive.
- K4: trees, 57 features, fitted on PIPAL, Mundlak minus usual, pair mode, JOD. Predicted: positive.
Confirmed = predicted sign and Holm p < .05.

**Side numbers.** Share of the variance of the JOD values that lies between pools; SROCC between the two scales, pooled and inside the pools; for every metric and model pair mode, pool mean removed, inside and predicted against measured pool levels on both scales; the change on JOD after the pool means of the JOD values are removed (control: should return to about the value of the original ratings); order of the 20 metrics on both scales.

**Limits, written now.** The levels rest on 540 cross-content pairs for 25 contents, so they are themselves uncertain; only 25 references; the JOD scale contains the original votes and is no independent experiment for the order inside a pool. If K1 is not confirmed, the explanation of the pool effect by the rating scale is not supported by this check, and the paper says so.

**Rules.** The script is written after this entry, because the columns of the file are not known; it follows the definitions above, and is committed before it is run. One run.

### 2027-01-01 — Results of the final measurement F4 (run once, by `code/pool_effect.py` at commit c72e2ae)

**Run.** The preparation passed: 125 VIF values computed again, 20 other pairs agree with their stored values, all five metrics reproduce 100 CSIQ pairs (SROCC .99998 or higher). All pooled correlations before and after the removal were computed again on another machine: identical (difference below 1e-15); intervals and p values were not.

**Mean change of SROCC over the 20 metrics when the pool mean of the scores is removed:**

| database | ratings | share of the ratings between pools | change [95% interval] | p (Holm) | metrics that gain |
|---|---|---|---|---|---|
| TID2013 | pool-relative | .0000 | +.0123 [.0052, .0187] | .0016 | 16 of 20 |
| PIPAL training part | pool-relative | .0009 | +.0695 [.0598, .0790] | .0016 | 20 of 20 |
| LIVE | absolute | .0210 | −.0157 [−.0251, −.0069] | .0016 | 2 of 20 |
| CSIQ | absolute | .0457 | −.0415 [−.0611, −.0208] | .0016 | 1 of 20 |
| KADID-10k | absolute | .0136 | −.0026 [−.0047, −.0006] | no prediction (raw p .0084) | 7 of 20 |

All four predicted signs are confirmed. "Not seen before" metrics, the only part that counts as a test: TID2013 +.0132 (p .015), PIPAL +.0512, LIVE −.0209, CSIQ −.0330, KADID-10k −.0070.

**Reading by the rules fixed before.** C1 is stated with these numbers. KADID-10k is not positive, so the additional statement foreseen for that case is not needed; its change is small, and for the classical metrics alone it is zero (+.0002). Metrics with a negative change on TID2013: MS-SSIM −.0012, FSIM −.0047, VSI −.0065, MS-SWD −.0313.

**Matched control** (ratings of the absolute databases made pool-relative): LIVE +.0042, CSIQ +.0218, KADID-10k −.0018. Larger on all three, as predicted; positive on two of three, so the second part of the prediction **fails for KADID-10k**. Pool-relative ratings alone therefore do not guarantee a gain for every database.

**Order of the metrics**, pair mode against removal, Kendall (pairs of 190 that change places): TID2013 .905 (9), PIPAL .547 (43), LIVE .642 (34), CSIQ .537 (44), KADID-10k .926 (7). Best metric: TID2013 VSI, then MDSI; PIPAL PieAPP in both; LIVE and CSIQ HaarPSI, then MDSI; KADID-10k MDSI in both.

### 2027-01-01 — Results of the external check F6 (run once, by `code/jod_check.py` at commit c0d9dcf)

**Run.** File fetched on the server, MD5 correct. The correlations of the 20 metrics with JOD were computed again on another machine: identical; those of the models, the intervals and the p values were not.

**Scale.** Share of the variance between pools: original .0000, JOD .0642. SROCC between the two scales: pooled .9526, inside the pools .9952. The publication gives .9407 for the pooled value; the reason for the difference is not known. All 3,000 names match, and the value inside the pools shows that the rows are joined correctly.

| | comparison (SROCC, all 3,000 images) | difference [95% interval] | p (Holm) | |
|---|---|---|---|---|
| K1 | change by removal of the pool mean, 20 metrics: JOD minus original | −.0438 [−.0700, −.0152]; original +.0123, JOD −.0316 [−.0553, −.0067] | .0048 | confirmed |
| K2 | public TOPIQ (PIPAL), anchored − plain, JOD | +.0172 [−.0035, +.0374] | .105 | **not confirmed** |
| K3 | `f1-cx-within` anchored − `f1-cx-usual` plain, JOD | +.0513 [.0329, .0699] | .0016 | confirmed |
| K4 | trees, 57 features, Mundlak − usual, JOD | +.0188 [.0119, .0268] | .0016 | confirmed |

**Reading.** For the same images the removal helps with ratings that carry no level and harms with ratings whose levels were measured: the sign follows the rating scale. The pool-aware fit and the complete network design also hold on the JOD scale. The gain of the anchor on the public TOPIQ weights has the predicted sign there, but with 25 references it cannot be told from zero; the paper must say so.

**The control did not return to the original value.** After removal of the pool means from JOD, the change is +.0352, not about +.0123. Looked at after the result, so this is an explanation and not a test: JOD pools differ in spread as well as in level (coefficient of variation of the pool SD .202, original ratings .037; correlation of pool mean and pool SD −.74). When the spread of the JOD pools is made equal too, the change is +.0074. The two scales therefore differ in level and in spread, and K1 cannot be assigned to the level alone.

### 2027-01-01 — Results of the final test F5 (scored once, by `code/replication.py` at commit c0d9dcf)

**Runs.** All 12 training runs, the control, the 36 feature-model fits and AHIQ went through at the first try. All 54 rows of correlations and all differences were computed again on another machine from the stored scores: identical; intervals and p values were not. Our plain AHIQ values on LIVE, CSIQ and TID2013 (.8971, .8288, .6479) equal those of the pyiqa benchmark list (same package).

| | comparison (SROCC, pair mode) | difference [95% interval] | p (Holm) | |
|---|---|---|---|---|
| J1 | TOPIQ trained on TID2013: complete design − usual, CSIQ and KADID-10k | −.0250 [−.0297, −.0202]; −.0140, −.0360 | .0016 | **not passed, significantly worse** |
| J2 | ConvNeXt trained on TID2013: the same | −.0045 [−.0080, −.0008]; −.0027, −.0063 | .0216 | **not passed, significantly worse** |
| J3 | AHIQ (trained on PIPAL by its authors): anchored − plain, LIVE and CSIQ | +.0209 [.0096, .0314]; +.0104, +.0313 | .0024 | passed |
| J4 | trees, 57 features, fitted on TID2013: Mundlak − usual, CSIQ and KADID-10k | +.0021 [.0007, .0036]; +.0031, +.0011 | .0072 | passed |

SROCC on CSIQ / KADID-10k: TOPIQ usual plain .9569/.8427, complete design .9429/.8066; ConvNeXt .9516/.9147 and .9489/.9084; trees usual .9618/.9258, Mundlak .9650/.9269.

**Secondary** (uncorrected). Anchor alone on networks trained on TID2013: TOPIQ −.0037 (p .0004), ConvNeXt −.0041 (p .059). Loss alone: TOPIQ −.0214, ConvNeXt −.0004 (p .68). AHIQ anchored: TID2013 −.0092 (p .70), KADID-10k +.0133 (p .0008). Control (trained on KADID-10k): +.0009 on LIVE and CSIQ (p .19), .0000 on TID2013, as predicted. Other feature arms fitted on TID2013: TabPFN 57 features Mundlak +.0131, centred +.0113; 11 classical metrics TabPFN +.0142 and +.0225, trees −.0002 (p .81) and +.0054.

**Reading by the rules fixed before.** The complete design is **not replicated**: the claim is limited to PIPAL. The anchor on published weights is replicated on a second network, but that network is also trained on PIPAL. The pool-aware fit is replicated, with about a tenth of the gain on PIPAL (F3, trees, LIVE and CSIQ: +.0250). The predictions for J1 and J2 were wrong. "Pool-relative training ratings" alone do not explain when the design helps.

**Looked at after the result (explanation, not a test).** What differs is the disagreement between the levels of the pools in the measurements and in the ratings. In both databases the ratings have no level (share of the variance between pools .0009 and .0000). Median share for the 20 metrics of F4: PIPAL .18, TID2013 .039; for the 11 classical metrics .27 and .020. In TID2013 the pools are nearly equal in measured quality, so equal mean ratings are nearly true and there is little to repair. In PIPAL they are not. F7 tests this explanation.

### 2027-01-01 — Protocol of the controlled experiment F7 (when do pool-relative training ratings harm?), fixed before any run

**Hypothesis.** The harm of pool-relative ratings, and with it the gain of a pool-aware model, grows with the disagreement between the pool levels of the measurements and those of the ratings in the training data. Without disagreement there is nothing to gain. It was formed after F5, so F1, F3 and F5 are no evidence for it; F7 is.

**State.** Known: F1 to F6. The selections below were drawn before this entry; the strongest dose was set by the between-pool share of the classical metrics, with no rating. Nothing has been trained on them.

**Part A, intervention.** KADID-10k (absolute ratings) as training data, 50 of 125 versions of each of the 81 references (`code/dose.py rows`, `f7_rows.npz`, three random selections per dose). Dose 0: ten images of each distortion level in each pool. Doses .5 and 1: the pools are tilted to strong or to weak distortions, by a tilt given out at random. Median between-pool share of the 11 classical metrics: about .019, .061, .130 (PIPAL .27). On the same images the ratings are used as they are ("abs") or after the mean rating of every pool is removed ("rel").
**Part B, natural variation.** The 197 training pools of PIPAL ordered by the distance of their mean classical metrics from the average pool; nearest 98 ("near", share .067) and farthest 98 ("far", share .381). No rating is used. These halves may differ in other ways, so part B is weaker evidence than part A.

**Models.** Trees as in F3 and F5, 57 features (and the 11 classical metrics), usual and Mundlak, pair mode, all doses. ConvNeXt-T network, doses 0 and 1, 11 epochs (about 5,600 steps), otherwise as in F1: usual loss and plain score on rel and abs ratings, complete design (loss inside pools, anchored score) on rel ratings. Three random states, each with its own selection: 18 runs.

**Targets.** LIVE, CSIQ, TID2013, pair mode; the mean of the three. All have been used before with KADID-10k-trained models; nothing is chosen here. VCL@FER and LIVE Multiply Distorted stay untouched.

**Primary comparisons (five, Holm; bootstrap over the references of the targets, 5,000 draws). Predicted: all positive.**
- L1: trees, 57 features, rel: (Mundlak − usual at dose 1) − (the same at dose 0).
- L2: network, rel: (complete design − usual at dose 1) − (the same at dose 0).
- L3: trees, usual fit: (abs − rel at dose 1) − (abs − rel at dose 0). Separates the missing levels from the uneven selection of images.
- L4: network, usual loss: the same as L3.
- L5: trees, PIPAL: (Mundlak − usual on far pools) − (the same on near pools).
Confirmed = positive and Holm p < .05. Secondary: every gain at every dose, anchor and loss separately, classical metrics.

**What is and is not new here.** That wrong levels harm a usual fit is expected from the construction (L3, L4). Open are the size, whether the pool-aware models recover it (L1, L2), whether the same pattern exists in PIPAL without intervention (L5), and whether the network design costs something at dose 0, as on TID2013.

**Reading, fixed now.** L1 to L4 confirmed: the paper states the condition, the disagreement of levels, as the reason, and recommends the design only when the between-pool share of the measurements is clearly above that of the ratings, which can be checked without training. L2 not confirmed: the network design stays a finding on PIPAL. L1 and L3 not confirmed: the explanation is dropped. L5 decides whether the explanation is also claimed for natural data. The intervals hold for the chosen selections and random states.

**Rules.** As in F1: one scoring after everything is complete (`code/dose.py score`), no repetition because of a result, technical repetitions are named.

### 2027-01-02 — Protocol of the test F8 (the network design on two halves of PIPAL), fixed before any run and before F7 is scored

**Why.** F7 changes the level differences between pools by selecting images of KADID-10k. Its part B looks at natural differences in PIPAL, but only with trees. F8 does part B with the network, because the network design is the claim that failed on TID2013 (J1, J2).

**State.** Known: F1 to F6. F7 is running and not scored; its tree scores exist on the server and have not been read against any rating.

**Data.** The halves of F7 part B, drawn without ratings (`code/halves.py rows`, `f8_rows.npz`): "near", the 98 training pools of PIPAL whose mean classical metrics are closest to the average pool (median between-pool share of the 11 classical metrics .067), and "far", the 98 farthest (.381). 11,368 images each. Ratings as published.

**Models.** ConvNeXt-T network as in F1: usual loss, plain score (8 x 1), and the complete design, loss inside pools with anchored score (2 x 4). 4 epochs, 5,684 steps, the number of steps of F1. Seeds 1, 2, 3: 12 runs. Targets LIVE, CSIQ, TID2013, pair mode, mean of the three.

**Primary comparisons (two, Holm; bootstrap over the references of the targets, 5,000 draws). Predicted: both positive.**
- M1: (complete design − usual on far) − (the same on near).
- M2: complete design − usual on far.
Confirmed = positive and Holm p < .05. Secondary: the gain on near, anchor and loss separately.

**Reading, fixed now.** M1 confirmed: on natural data too, the gain of the network design grows with the level differences. M2 alone: the design helps on far pools, but the dependence is not shown. Neither: the paper does not claim the explanation for networks on natural data, whatever F7 gives. The two halves can differ in other ways (kind of content, mean quality), which the paper says.

**Rules.** As in F1: one scoring after everything is complete (`code/halves.py score`), no repetition because of a result.

### 2027-01-02 — Results of the controlled experiment F7 (scored once, by `code/dose.py` at commit 88d25f3)

**Runs.** 18 of 18 training runs and all 96 tree fits at the first try. All 132 rows of correlations and the five primary differences were computed again on another machine: identical; intervals and p values were not. Gap in the records: the result file of a run overwrites the name of its selection with the number of rows. The stored mean and standard deviation of the training ratings identify the intended selection for every one of the 18 runs.

**Primary comparisons** (SROCC, mean of LIVE, CSIQ and TID2013; all Holm p .0020; positive on each target and for each of the three random states):

| | comparison | difference [95% interval] | |
|---|---|---|---|
| L1 | trees, rel: gain of Mundlak at dose 1 minus at dose 0 | +.0067 [.0053, .0080] | confirmed |
| L2 | network, rel: gain of the complete design at dose 1 minus at dose 0 | +.0074 [.0043, .0105] | confirmed |
| L3 | trees, usual: harm of missing levels at dose 1 minus at dose 0 | +.0084 [.0068, .0098] | confirmed |
| L4 | network, usual: the same | +.0095 [.0066, .0121] | confirmed |
| L5 | trees, PIPAL: gain of Mundlak on far minus on near pools | +.0355 [.0302, .0411] | confirmed |

**Mean SROCC of the three targets:**

| training data | share of the classical metrics between pools | usual fit, trees | Mundlak, trees | usual, network | complete design, network |
|---|---|---|---|---|---|
| KADID-10k selection, rel, dose 0 | .019 | .9520 | .9522 | .9510 | .9515 |
| dose .5 | .061 | .9499 | .9516 | – | – |
| dose 1 | .130 | .9435 | .9504 | .9421 | .9501 |
| the same with absolute ratings, dose 0 / 1 | .019 / .130 | .9513 / .9512 | .9517 / .9516 | .9504 / .9511 | – |
| PIPAL, near pools | .067 | .9292 | .9356 | (F8) | (F8) |
| PIPAL, far pools | .381 | .8940 | .9359 | (F8) | (F8) |

**Secondary** (uncorrected). Network, dose 1: anchor alone +.0060 (p .0004), loss alone +.0020 (p .023); at dose 0 the complete design changes nothing (+.0006, p .60). With absolute ratings the Mundlak form changes little at any dose (57 features: at most +.0005).

**Reading by the rules fixed before.** L1 to L4 are confirmed: the disagreement between the pool levels of the measurements and of the ratings is stated as the reason, and the design is recommended only when the between-pool share of the measurements is clearly above that of the ratings; this can be checked before training. L5 is confirmed, so the explanation is also claimed for natural data, with trees; the limit of part B stays (the halves may differ in other ways).

**Limits to state.** In the intervention the effect is small in absolute terms (.007 to .010), partly because these models are close to the ceiling on the targets; the largest dose reaches about half of the share of PIPAL. That the network design costs accuracy when trained on TID2013 (J1, J2) is not explained by F7: at dose 0 it costs nothing on average. TID2013 has 25 photographs only; whether that is the reason was not tested.

### 2027-01-02 — Results of the test F8 (scored once, by `code/halves.py` at commit f99f650)

**Runs.** 12 of 12 at the first try. All 24 rows of correlations and all differences were computed again on another machine: identical; intervals and p values were not. Settings and training selection of every run were checked from the stored files.

| | comparison (SROCC, mean of LIVE, CSIQ, TID2013) | difference [95% interval] | p (Holm) | |
|---|---|---|---|---|
| M1 | gain of the complete design on far pools minus on near pools | +.0173 [.0106, .0227]; +.0117, +.0191, +.0211; seeds +.0246, +.0083, +.0189 | .0008 | confirmed |
| M2 | complete design − usual, far pools | +.0451 [.0353, .0526]; +.0191, +.0462, +.0702 | .0008 | confirmed |

Mean SROCC: usual near .8680, far .8618; complete design near .8958, far .9069. Secondary (raw p .0004 each): gain on near +.0279; anchor alone near +.0156, far +.0319; loss alone near +.0123, far +.0132.

**Reading by the rules fixed before.** M1 and M2 confirmed: on natural data too, the gain of the network design grows with the level differences between the pools.

**Limits to state.** (1) The between-pool share does not give the size of the gain across databases: the near half of PIPAL (share .067) gains +.0279, KADID-10k at dose 1 (share .130, F7) +.0080. Within one database the share orders the gains; something else in PIPAL also contributes, and F7 and F8 do not show what. (2) The growth comes from the anchor; the gain of the loss is about equal on both halves, so the explanation by level differences is not supported for the loss.

### 2027-01-02 — Protocol of the test F9 (few training photographs), fixed before any run

**Why.** F7 and F8 explain when there is something to gain. They do not explain why the complete design costs accuracy when the TOPIQ architecture is trained on TID2013 (J1, −.0250, nearly all from the loss). TID2013 has 25 references. Hypothesis: with few photographs the loss inside pools, which takes four versions of each of four photographs per step, sees too little variety of content.

**Data.** KADID-10k, 3,000 images in both sets (the size of TID2013), the same number of each distortion level in each pool, mean rating of every pool removed: "n25", 25 random references with 120 images each; "n75", 75 random references with 40 images each (`code/photos.py rows`, `f9_rows.npz`, drawn without ratings, one selection per seed). Median between-pool share of the classical metrics .007 to .026, so there is almost no disagreement of levels.

**Models.** TOPIQ-FR architecture with the settings of F5: 4 x 4, 60 epochs, 11,220 steps. Usual loss with plain score, and the complete design. Seeds 1, 2, 3: 12 runs. Targets LIVE, CSIQ, TID2013, pair mode, mean of the three.

**Primary comparisons (two, Holm; bootstrap as before). Predicted: both positive.**
- N1: gain of the complete design with 75 photographs minus gain with 25.
- N2: usual − complete design with 25 photographs (the cost seen on TID2013).
Confirmed = positive and Holm p < .05. Secondary: gains per set, anchor and loss separately.

**Reading, fixed now.** Both confirmed: the cost on TID2013 is put down to the small number of photographs, and the paper advises against the loss inside pools for such databases. N2 alone: the cost appears without level differences, whatever the number of photographs. N2 not confirmed: the cost on TID2013 stays unexplained, and the paper says so. The two sets also differ in images per photograph (120 against 40); these cannot be separated at equal size.

**Rules.** As in F1: one scoring after everything is complete (`code/photos.py score`), no repetition because of a result.

### 2027-01-02 — Protocol of the final test F10 (the two databases kept in reserve), fixed before F9 is known and before anything is computed on them

**Why.** LIVE, CSIQ and TID2013 have now been used in F1 to F8. VCL@FER and LIVE Multiply Distorted have never been scored with a model trained on PIPAL. The owner approved their use for one final test on 2 January. After it no database is in reserve; nothing may be changed in the models because of it.

**Data.** VCL@FER: 23 references, 552 images, four distortions, MOS. LIVE Multiply Distorted: 14 references (without "wheel", which KADID-10k also has), 420 images, two distortions one after the other, DMOS of two sessions pooled as in E17. Both have absolute ratings. No photograph shared with PIPAL (`overlap_pipal_extra.log`). Models trained on KADID-10k were scored on both before (stages 6 to 8), and HaarPSI and VSI as well (HaarPSI on VCL@FER .9465), so the level of difficulty is known; the between-pool share of their ratings was measured on training parts of VCL@FER.

**Models.** Stored weights of F1 (TOPIQ and ConvNeXt, usual and complete design, seeds 1 to 3), public TOPIQ trained on PIPAL, AHIQ, and the trees of F3 (57 features and 11 classical metrics, usual and Mundlak), which are fitted again with the same settings and must give the stored CSIQ scores. Nothing is trained or chosen. Three networks must reproduce their stored CSIQ scores (SROCC above .9999). The images must have the digest of the copies on the laptop.

**Primary comparisons (five, Holm; SROCC in pair mode, mean of the two databases; bootstrap over whole references, 5,000 draws, seed 0). Predicted: all positive.**
- R1: TOPIQ, complete design − usual.
- R2: ConvNeXt, complete design − usual.
- R3: public TOPIQ, anchored − plain.
- R4: AHIQ, anchored − plain.
- R5: trees, 57 features, Mundlak − usual.
Passed = positive, Holm p < .05, and no database below −.005, as in F1.

**Secondary** (uncorrected): anchor and loss separately; control with the public weights trained on KADID-10k (predicted: below .005 in size); trees with classical metrics; the gain on far minus the gain on near pools for the networks of F8; our four pool-aware models against HaarPSI.

**Reading, fixed now.** A claim that is passed is stated as confirmed on unseen databases. A claim that is not passed is stated with this result next to it in the same table; with 23 and 14 references the intervals are wide, so "not passed" is not read as "no effect" when the interval includes the gain of F1, F3 or F5. The comparison with HaarPSI is reported whatever it gives.

**Rules.** One scoring after everything is complete (`code/reserve.py score`). No repetition because of a result. Ratings of these databases are not printed or stored in the repository. VCL@FER is downloaded from its own page only, after the owner has accepted its terms, and is not passed on.

### 2027-01-02 — Results of the test F9 (scored once, by `code/photos.py` at commit 53ffcf1)

**Runs.** 12 of 12 at the first try. All 24 rows of correlations and all differences were computed again on another machine: identical; intervals and p values were not. Settings and selection of every run were checked from the stored files.

| | comparison (SROCC, mean of LIVE, CSIQ, TID2013) | difference [95% interval] | p (Holm) | |
|---|---|---|---|---|
| N1 | gain of the complete design with 75 photographs minus with 25 | +.0002 [−.0020, .0026]; seeds +.0051, +.0029, −.0073 | .78 | **not confirmed** |
| N2 | usual − complete design, 25 photographs | −.0029 [−.0050, −.0009]; seeds −.0013, −.0032, −.0042 | .0128 | **not confirmed, opposite sign** |

Complete design − usual: +.0029 with 25 photographs, +.0031 with 75. Loss alone with 25 photographs: +.0035.

**Reading by the rules fixed before.** The cost of the complete design on TID2013 (J1, J2) is not explained by the small number of photographs, and the paper says that it is unexplained. Both predictions were wrong.

**Limits.** Tested with KADID-10k only; an interaction with something else in TID2013 is not excluded. The three n75 selections share 69 or 70 of their 75 references (81 exist), so they are less independent than the n25 selections (7 to 9 shared).

**Before F10.** `code/strip_labels.py`, which writes the local rating files, was missing in the repository; it was added in commit cdbd7be together with the ignore rules. F10 had not been scored.

### 2027-01-02 — Protocol of the test F11 (comparison with known ways to train without pool levels), fixed before any run and before the result of F10 is known

**Why.** F1 compares the complete design only with the usual loss. Two known methods also avoid wrong pool levels in training: a loss on the order inside a reference, and a free offset for every pool. Without them the paper cannot say whether the design adds anything. The argument for the anchor also makes a prediction: no method of this kind tells the network the level of a pool in training, so the level of its plain score is arbitrary in pair mode, and the anchor should help all of them.

**Methods.** PIPAL as in F1 (197 references), both architectures, seeds 1 to 3, settings of F1; only the loss differs (checked field by field). Nothing is tuned.
- "rank": fidelity loss on all pairs of versions of the same reference in the batch, Thurstone probability with fixed variance, only the order of the ratings (as in UNIQUE and A-FINE). Batches as for the complete design.
- "offset": usual loss on prediction plus one learned offset per training pool (fixed effects); the offsets are not used for prediction. Batches as for the usual loss; learning rate of the offsets ten times that of the head, no weight decay.
These are our implementations of the ideas inside our training, not the published systems. The usual and the complete arms are the stored runs of F1, whose results are known.

**Primary comparisons (eight, Holm; SROCC in pair mode, mean of LIVE and CSIQ as in F1; bootstrap over references, 5,000 draws). Predicted: all positive.**
- S1, S2: rank, anchored − plain (TOPIQ, ConvNeXt).
- S3, S4: offset, anchored − plain (TOPIQ, ConvNeXt).
- S5, S6: complete design − rank plain (TOPIQ, ConvNeXt).
- S7, S8: complete design − offset plain (TOPIQ, ConvNeXt).
Passed as in F1. Secondary (uncorrected): the same on TID2013 and KADID-10k; complete design − anchored rank and − anchored offset; rank and offset plain − usual plain.

**Reading, fixed now.** S1 to S4 passed: the anchor is stated as a general addition to training without pool levels. S5 to S8 passed: the complete design is better than the known methods as they are normally used. If rank or offset with the anchor is better than the complete design, the paper says so, and recommends the better loss together with the anchor as a finding of this test, not as a planned method. LIVE and CSIQ have been used in F1 to F9, so this is a comparison of methods and no confirmation on unseen data; that is F10.

**Rules.** As in F1: one scoring after everything is complete (`code/alternatives.py score`), no repetition because of a result.

### 2027-01-02 — Results of the final test F10 on the two reserved databases (scored once, by `code/reserve.py` at commit fc4e979)

**Runs.** Images identical to the copies on the laptop; three networks and all 12 tree fits reproduce their stored CSIQ scores (SROCC 1.000000). All 56 rows, all differences, and here also the intervals and p values of the primary comparisons were computed again on another machine: identical.

**None of the five primary comparisons is passed.**

| | comparison (SROCC, pair mode) | mean [95% interval] | p (Holm) | VCL@FER | LIVE Multiply Distorted |
|---|---|---|---|---|---|
| R1 | TOPIQ, complete design − usual | +.0145 [−.0005, .0299] | .246 | +.0272 [.0130, .0406] | +.0017 [−.0230, .0299] |
| R2 | ConvNeXt, complete design − usual | +.0136 [−.0011, .0273] | .246 | +.0351 [.0162, .0523] | −.0079 [−.0291, .0140] |
| R3 | public TOPIQ, anchored − plain | +.0095 [−.0070, .0260] | .597 | +.0266 [.0099, .0426] | −.0076 [−.0346, .0222] |
| R4 | AHIQ, anchored − plain | +.0084 [−.0139, .0292] | .597 | +.0099 [−.0229, .0382] | +.0069 [−.0216, .0361] |
| R5 | trees, Mundlak − usual | +.0095 [.0001, .0198] | .244 | +.0298 [.0207, .0398] | −.0108 [−.0268, .0074] |

**Mean SROCC of the two databases:** HaarPSI .9068 (VCL@FER .9465, LIVE Multiply Distorted .8672); public TOPIQ plain .8962, anchored .9057; TOPIQ usual .8731, complete .8876; ConvNeXt usual .8660, complete .8796; trees usual .8766, Mundlak .8861; AHIQ .8569, anchored .8653.

**Reading by the rules fixed before.**
- No claim is confirmed on unseen databases. Each is stated with this result next to it.
- The interval includes the earlier gain for R1 (H1 +.0167) and R4 (J3 +.0209): there the test does not decide. It does not include it for R2 (H2 +.0320), R3 (H3 +.0277) and R5 (F3, trees, LIVE and CSIQ +.0250): there the gain is smaller than on LIVE and CSIQ.
- The prediction for the control failed: the anchor costs .0097 [.0017, .0172] for the public weights trained on KADID-10k. The anchor is not harmless for models trained on absolute ratings, and the paper must not recommend it for them.
- HaarPSI, which is not trained, is above three of the four pool-aware models (TOPIQ −.0193, ConvNeXt −.0272, trees −.0207) and level with the public TOPIQ with anchor (−.0012, p .72).

**Seen after the result, not a test.** Single distortions (VCL@FER) show gains of the size of F1 to F3 for four of five models; two distortions one after the other (LIVE Multiply Distorted) show none, in neither of its two sessions. Possible reasons are the kind of distortion, the larger share of the rating variance between pools (.086 against .020) and chance with 14 references; this test cannot separate them. The unadjusted intervals on VCL@FER alone must not be presented as a confirmation.

No database is in reserve any more.

### 2027-01-02 — Results of the test F11 (scored once, by `code/alternatives.py` at commit 7ffbed1)

**Runs.** 12 of 12 at the first try; every stored setting equals that of the F1 run except the loss. All 64 rows, all differences on LIVE and CSIQ, and all intervals and p values were computed again on another machine: identical.

**All eight primary comparisons are passed (SROCC, pair mode, mean of LIVE and CSIQ; Holm p .0032 each).**

| | comparison | TOPIQ | ConvNeXt |
|---|---|---|---|
| S1, S2 | rank, anchored − plain | +.0420 [.0280, .0544] | +.0032 [.0014, .0049] |
| S3, S4 | offset, anchored − plain | +.0208 [.0134, .0269] | +.0227 [.0159, .0280] |
| S5, S6 | complete design − rank plain | +.0377 [.0238, .0498] | +.0077 [.0043, .0105] |
| S7, S8 | complete design − offset plain | +.0157 [.0072, .0230] | +.0287 [.0206, .0354] |

**Losses alone, all with the anchor (secondary, uncorrected): complete design minus**

| | TOPIQ, LIVE and CSIQ | TOPIQ, TID2013 and KADID-10k | ConvNeXt, LIVE and CSIQ | ConvNeXt, TID2013 and KADID-10k |
|---|---|---|---|---|
| anchored rank | −.0043 [−.0090, .0002] | −.0066 [−.0133, .0001] | +.0045 [.0016, .0073] | +.0319 [.0270, .0369] |
| anchored offset | −.0051 [−.0095, −.0007] | +.0383 [.0312, .0467] | +.0061 [.0036, .0086] | +.0280 [.0222, .0338] |

**Reading by the rules fixed before.**
- S1 to S4: the anchor is stated as a general addition to training without pool levels. It helped with every seed. For ConvNeXt with the ranking loss the gain is small.
- S5 to S8: the complete design is better than the two methods as they are normally used. These comparisons contain the gain of the anchor and say nothing about the loss alone.
- For TOPIQ the complete design is not the best on LIVE and CSIQ: the anchored offset method is .0051 better, and the anchored ranking loss is not worse on any pair of databases. The paper says so. No loss is best for both architectures and all databases, so none is recommended as the best one; the within loss is not presented as superior to a ranking loss in general.

**Limits.** The intervals cover the choice of references, not of seeds (three per arm): the sign of the anchored comparisons changes with the seed in several cells. Our implementations, nothing tuned. LIVE and CSIQ are not unseen data, and F10 did not confirm the gain of the anchor on unseen databases. The anchor costs accuracy for weights trained on absolute ratings (F10).

### 2027-01-02 — Protocol of the final test F12 (two databases never used before), fixed before either database is downloaded

**Why.** F10 did not confirm the gains on unseen databases, with 37 references and wide intervals. After F10 the owner decided to go on with experiments. F12 repeats the question with about twice as many references. It was added because of the result of F10; the paper says this, and always reports F10 and F12 together.

**Databases, chosen by their public descriptions only.** CID22, validation set (Cloudinary, CC BY-SA 4.0): 49 references, 4,292 compressed images, ratings on one absolute scale by rated anchor images. CID:IQ (Colourlab, NTNU, Zenodo 17376246, CC BY 4.0): 23 references, 690 images, six distortions. Looked at and not taken: TID2008 (the references of TID2013), DISRQAD (rated without showing the reference), MDID and QADS (no official page without login found). Published correlations of some metrics on CID22 were seen on its page (SSIM, LPIPS and others), none of our models or of HaarPSI.

**Ratings.** CID22: the published score of the image. CID:IQ has ratings at two viewing distances: each set is standardised and the two are averaged. The direction of the scales is taken from the documentation, never from a correlation. Loaders are written from file names and documentation and are committed before the scoring.

**Overlap.** Before the scoring all references are compared with those of PIPAL (training) and KADID-10k. A reference that is also in PIPAL's training part is removed with its pool, and this is recorded.

**Models.** The stored weights of F1 and F11, public TOPIQ (PIPAL and KADID-10k), AHIQ, HaarPSI. No training. The tree models are left out: their 119 features are not computed for these databases.

**Primary comparisons (five, Holm; SROCC in pair mode, mean of the two databases; bootstrap over references, 5,000 draws). Predicted: all positive.**
- U1, U2: usual loss, anchored − plain (TOPIQ, ConvNeXt).
- U3: public TOPIQ trained on PIPAL, anchored − plain.
- U4, U5: complete design − usual (TOPIQ, ConvNeXt).
U1 and U2 are primary here and were secondary in F10 (+.0106 and +.0156 there), because after F11 the anchor is the main claim. Passed as in F10: Holm p < .05, difference above 0, no database below −.005.
Secondary (uncorrected): AHIQ; the KADID-10k control (predicted after F10: not above 0); ranking loss and free offsets, anchored − plain; losses alone; differences to HaarPSI; and the mean of the four databases of F10 and F12, a summary and not a test.

**Expected precision, from known data.** On the compressed images of LIVE and CSIQ the five gains are +.012 to +.048 with standard errors of .004 to .010 for 29 or 30 references. CID22 has a narrower quality range, so the gain there may be smaller.

**Reading, fixed now.** Comparisons that pass are stated as confirmed on these two databases, next to F10. If U1 to U3 fail, the paper presents no gain as confirmed on unseen data, and its main claim is the explanation (F4, F6 to F8). **F12 is the last confirmation test: no further database is added because of its result.**

**Rules.** One scoring after everything is complete (`code/fresh.py score`), no repetition because of a result.

### 2027-01-02 — F12: loaders, checks and overlap, before any score and before any rating is used

**Files.** CID22_validation_set.zip (SHA-256 ab358e9b…d1381) and CIDIQ.zip (MD5 as on Zenodo), identical on both machines. CID22: 4,292 images and 49 references, MCOS (higher = better); the 49 rows of the references are left out. CID:IQ: 690 images and 23 references, rows in the order of the authors' RunMetrics.m. Direction of CID:IQ from the paper: 1 "Bad quality", 9 "Excellent quality" (read through a search result; the PDF itself could not be opened). Of the rating files only names, sizes, finiteness and the range of the scale were looked at.

**Overlap.** SIFT with homography against PIPAL and KADID-10k reported 5 pairs at or above the threshold of 25 (CID22 2, CID:IQ 3), and 2 more between the two new databases. All were looked at side by side: different photographs, consistent keypoints on repeated structures. **All 72 references stay.**

**Correction of an earlier step.** The same look at the three PIPAL references left out since December (A0028 and A0218 as shared with KADID-10k I71 and I38, A0165 as shared with CSIQ aerial_city) shows different photographs: these were false matches. The consequence is only that 197 instead of 200 references were used for training, the same for all arms; no result changes and nothing is run again. The paper must not say that these photographs are shared; it says that three references were left out because of an automatic check that was too strict.

### 2027-01-02 — Results of the final test F12 (scored once, by `code/fresh.py` at commit bc0c074)

**Runs.** 28 models on both databases; all ten repeated CSIQ scorings reproduce the stored scores. All 46 rows, all differences, and the intervals and p values of the primary comparisons were computed again on another machine: identical.

**All five primary comparisons are passed.**

| | comparison (SROCC, pair mode) | mean [95% interval] | p (Holm) | CID22 | CID:IQ |
|---|---|---|---|---|---|
| U1 | TOPIQ, usual loss, anchored − plain | +.1319 [.0833, .1769] | .0020 | +.2226 [.1310, .3077] | +.0412 [.0102, .0716] |
| U2 | ConvNeXt, usual loss, anchored − plain | +.1706 [.1214, .2115] | .0020 | +.3036 [.2233, .3742] | +.0377 [−.0130, .0799] |
| U3 | public TOPIQ, anchored − plain | +.1477 [.0910, .1953] | .0020 | +.2414 [.1338, .3354] | +.0540 [.0203, .0851] |
| U4 | TOPIQ, complete design − usual | +.0647 [.0077, .1152] | .025 | +.0683 [−.0400, .1675] | +.0612 [.0307, .0904] |
| U5 | ConvNeXt, complete design − usual | +.1789 [.1266, .2233] | .0020 | +.2961 [.2057, .3741] | +.0617 [.0140, .1015] |

**SROCC, mean of the two:** HaarPSI .844 (CID22 .859, CID:IQ .830); public TOPIQ .713, anchored .861; the same network trained on KADID-10k .836, anchored .879; TOPIQ usual .634, anchored .765, complete .698; ConvNeXt usual .641, anchored .811, complete .819; AHIQ .422, anchored .525.

**Reading by the rules fixed before.**
- U1 to U5 are stated as confirmed on CID22 and CID:IQ, always next to F10, where none of its five comparisons passed.
- The prediction for the KADID-10k control failed again, now in the other direction (+.0433 [.0235, .0614]; in F10 −.0097). Part of the gain is therefore not specific to training without pool levels. The anchor is not recommended for absolute ratings in general: its effect there has both signs.
- TOPIQ, loss alone: −.0672 [−.1062, −.0283]. The complete design passes U4 through its anchor only; with F11 this is the second test in which its loss is not the better one for TOPIQ. **The recommendation of the paper is the anchor, not the loss.**
- No network trained on PIPAL is above HaarPSI on CID22 (best: public TOPIQ with anchor, .839 against .859). On the mean of the two databases that network is level with HaarPSI (+.0170 [−.0044, .0388]).
- AHIQ: +.245 on CID22, −.038 on CID:IQ.

**F10 and F12 together (mean of four databases, summary and not a test):** U1 +.071, U2 +.093, U3 +.079, U4 +.040, U5 +.096; all intervals above 0. The means are carried by CID22. The `passed` field in this block of f12_tests.json has no meaning.

**Seen after the result, not a test.** Without CID22 the mean of the other three unseen databases is U1 +.021, U2 +.023, U3 +.024, U4 +.030, U5 +.030. On CID22 no single reference carries the gain (U1 +.199 to +.242, U2 +.281 to +.313, U3 +.219 to +.266 when one is left out; almost the same without the four references that are not numbered stock photographs). Inside one reference the anchor changes nothing by construction; there the complete design of TOPIQ is worse than the usual one on CID22 (−.080) and that of ConvNeXt slightly better (+.018).

**No further confirmation test follows.**

### 2027-01-02 — Protocol of the tests F13 and F14, fixed before anything of them is computed

**Status.** Neither is a confirmation on unseen data: all eight databases have been scored before, and the gains of the anchor on them are known (F1, F5, F10, F12). F13 tests an explanation of their different size that was formed after F12. F14 tests whether the gain holds for another family of networks.

**F13: when does the anchor help?** Explanation: a network trained with the usual loss on PIPAL gives every reference its own arbitrary level s(R, R). This level disturbs the order across references the more, the smaller the real quality differences are. Therefore the gain of the anchor should be larger for mild distortions (as in CID22), and the spread of the levels should tell its size without any rating.
- V1, V2, V3 (TOPIQ usual, ConvNeXt usual, public TOPIQ): gain (anchored − plain, SROCC) on the mild half minus gain on the strong half, mean of CSIQ, TID2013, KADID-10k and CID:IQ. Mild: distortion levels 1 and 2 of the file names; strong: the two highest. Mean HaarPSI falls with the level in all four (checked; no rating). Bootstrap over references, the same draws in both halves, 5,000. Predicted: positive.
- V4: rank correlation over the eight databases between the ratio SD of s(R, R) over references / SD of the anchored score over images (no rating) and the gain; mean over TOPIQ, ConvNeXt, public TOPIQ and AHIQ. p from all 40,320 permutations of the databases, the same permutation for all networks. Predicted: positive.
Holm over the four. Secondary: the same subtraction with the level of another reference (placebo; predicted: no gain). Stored scores only, no network is run.
Reading: if V1 to V3 are confirmed, the paper says that the anchor matters most for mild distortions. If V4 is confirmed, the ratio is offered as a check before use. What is not confirmed is stated as an open explanation. Limits known now: a lower plain SROCC in the mild half leaves more room for a gain, and the gains entering V4 were seen before (the ratios were not).

**F14: two vision transformers.** DINOv2 ViT-S/14 and CLIP ViT-B/16 as backbones of our comparison network, trained on PIPAL with exactly the settings of f1-cx-usual (usual loss, no anchor; only the backbone differs), seeds 1 to 3. Nothing is tuned.
- W1 (DINOv2), W2 (CLIP): anchored − plain, mean of all eight databases. Predicted: positive. Holm over the two, bootstrap over references, 5,000 draws. Secondary: the two groups of four databases.
Reading: confirmed means that the anchor also helps networks with transformer backbones. Failure is reported and limits the claim to the networks where it helped.

**Rules.** Each is scored once (`code/explain.py score13`, `score14`), no repetition because of a result. F13 does not wait for F14.

### 2027-01-02 — Results of the test F13 (scored once, by `code/explain.py` at commit b54606e)

All values, intervals and p values were computed again on another machine: identical.

| | gain of the anchor, mild half − strong half | mean [95% interval] | p (Holm) | CSIQ | TID2013 | KADID-10k | CID:IQ | |
|---|---|---|---|---|---|---|---|---|
| V1 | TOPIQ | +.1011 [.0695, .1285] | .0016 | +.196 | +.096 | +.074 | +.039 | confirmed |
| V2 | ConvNeXt | +.1459 [.1113, .1711] | .0016 | +.272 | +.090 | +.119 | +.103 | confirmed |
| V3 | public TOPIQ | +.1185 [.0822, .1468] | .0016 | +.274 | +.118 | +.067 | +.015 | confirmed |
| V4 | rank correlation of ratio and gain, eight databases | +.565 | .051 | | | | | **not confirmed** |

Gain in the mild half +.057 to +.292, in the strong half −.009 to +.042. V4 per network: TOPIQ +.76, ConvNeXt +.69, public TOPIQ +.79, AHIQ +.02. Placebo (level of another reference): a loss in all 32 cells, mean −.047.

**Reading by the rules fixed before.**
- V1 to V3: the paper says that the anchor matters most for mild distortions, which agrees with the large gain on CID22.
- V4: the ratio is **not** offered as a check before use. AHIQ is not left out afterwards to make it pass. That the ratio follows the gain for three of four networks may be shown as an observation, with AHIQ and the p value next to it.
- The placebo shows that the level of the image's own reference is needed.

**Limits.** In the mild half the plain SROCC is far lower (.35 to .73 against .67 to .86), so there is more room for a gain. Two of the intervals on CID:IQ alone include 0. None of this explains the missing gain on LIVE Multiply Distorted beyond its double, hence strong, distortions, which is a guess.

### 2027-01-02 — Results of the test F14 (scored once, by `code/explain.py` at commit b54606e)

**Runs.** 6 of 6 at the first try; every stored setting equals that of f1-cx-usual except the backbone. All values, intervals and p values were computed again on another machine: identical.

| | network (usual loss on PIPAL), anchored − plain | mean of eight databases [95% interval] | p (Holm) | per seed | without CID22 (not a test) | |
|---|---|---|---|---|---|---|
| W1 | DINOv2 ViT-S/14 | +.0649 [.0499, .0765] | .0008 | +.069, +.064, +.062 | +.029 | confirmed |
| W2 | CLIP ViT-B/16 | +.0519 [.0379, .0638] | .0008 | +.046, +.051, +.059 | +.026 | confirmed |

Per database (DINOv2 / CLIP): LIVE +.015 / +.012, CSIQ +.041 / +.039, TID2013 +.048 / +.040, KADID-10k +.039 / +.029, VCL@FER +.028 / +.028, LIVE Multiply Distorted +.001 / −.000, CID22 +.316 / +.232, CID:IQ +.033 / +.035. The intervals are above 0 for seven of the eight databases, for both networks.

**Reading by the rules fixed before.** The anchor also helps networks with transformer backbones. The paper always gives the mean with and without CID22, and says that LIVE Multiply Distorted shows no gain with any network. This is no confirmation on unseen data, and it says nothing about the complete design. Both stay below HaarPSI on CID22 (.769 and .723 against .859).

### 2027-01-02 — Protocol of the tests F15 and F16, fixed before anything of them is computed

**Status.** Added because the owner asked for more experiments after F14. Both examine the method itself on the eight databases already used; neither is a confirmation on unseen data.

**F15: the anchor in the training or afterwards?** So far the anchor is subtracted after a training with the usual loss. The obvious alternative is to train with it. Argument for afterwards: PIPAL's ratings hide the level of each pool. With s(R, R) = 0 forced in the training, the network has to explain wrong pool levels by the distortions; without it, it can put them into s(R, R), which the anchor then removes.
Runs: TOPIQ and ConvNeXt, seeds 1 to 3, settings of f1-tq-usual and f1-cx-usual (checked field by field), only the anchor is on. Mean of the eight databases, SROCC in pair mode.
- Y1, Y2 (TOPIQ, ConvNeXt): anchor afterwards − anchor in the training. Predicted: positive.
- Y3, Y4 (TOPIQ, ConvNeXt): anchor in the training − usual without anchor. Predicted: positive.
Holm over the four. Secondary: the same without CID22.
Reading: Y1 and Y2 confirmed: the paper recommends the anchor afterwards, which needs no new training. If the training with the anchor is better, the paper says so and recommends it where a new training is possible. No clear difference: both are named as possible, and the one without training is preferred for its cost only.

**F16: how much is subtracted?** Score q = s(D, R) − b · s(R, R) with b from 0 to 1.5 in steps of .25, for the five networks TOPIQ, ConvNeXt, public TOPIQ, DINOv2 and CLIP (usual training; stored scores), mean over networks and the eight databases.
- X1: b = 1 minus b = .5. X2: b = 1 minus b = 1.5. Predicted: both positive. Holm over the two. Secondary: per network, and without CID22; the whole curve is shown.
Reading: confirmed means that the full subtraction, which follows from the argument and has no free parameter, is also better than half or one and a half times of it. If another b is better, the paper shows the curve and keeps b = 1 as the value fixed in advance; b is not tuned on these databases.

**Rules.** Each is scored once (`code/explain.py score15`, `score16`), bootstrap over references with 5,000 draws, no repetition because of a result. F16 does not wait for F15.

**Correction of wording in the F14 entry.** "No gain with any network" on LIVE Multiply Distorted means no clear gain: the differences there lie between −.008 and +.007 and no interval is above 0.

**Remark on F15, written while it runs and before anything is scored.** `--anchor=1` also frees one learned offset for all images of the training database (start 2.019). F15 therefore differs from f1-*-usual by the anchor and by this offset, which the anchor needs because its zero is the undistorted image. The paper says this. The note in the header of `code/poolfr.py` was completed (comment only): with the usual loss s(R, R) does not cancel and is trained.

### 2027-01-02 — Results of the test F16 (scored once, by `code/explain.py` at commit 5058ed3; F15 was still training)

All values, intervals and p values were computed again on another machine: identical.

| | mean over five networks and eight databases | difference [95% interval] | p (Holm) | without CID22 | |
|---|---|---|---|---|---|
| X1 | b = 1 minus b = .5 | +.0208 [.0130, .0282] | .0008 | +.0084 [.0045, .0114] | confirmed |
| X2 | b = 1 minus b = 1.5 | +.0234 [.0133, .0335] | .0008 | +.0071 [.0027, .0115] | confirmed |

Mean SROCC for b = 0, .25, .5, .75, 1, 1.25, 1.5: .8150, .8331, .8509, .8658, **.8717**, .8638, .8482; without CID22 .8604, .8707, .8792, .8852, **.8876**, .8857, .8805. Both differences are positive for each of the five networks.

**Best b per database (mean of the networks; description, not a test).** LIVE, VCL@FER and CID22 1; CSIQ and KADID-10k 1.25; TID2013 1.5 (end of the grid); CID:IQ .75; LIVE Multiply Distorted .25.

**Reading by the rules fixed before.** The full subtraction, which has no free parameter, is better than half and than one and a half times of it. The paper does not say that b = 1 is the optimum: .75 and 1.25 are close and were not tested, and the best value depends on the database. The curves per database are shown next to the mean. b stays 1.

### 2027-01-02 — Results of the test F15 (scored once, by `code/explain.py` at commit 5058ed3)

**Runs.** 6 of 6 at the first try; the stored settings equal those of F1 except the anchor and the learned global offset (end values 1.55 to 1.66 for TOPIQ, 1.30 to 1.32 for ConvNeXt). All values, intervals and p values were computed again on another machine: identical.

| | mean of eight databases | difference [95% interval] | p (Holm) | per seed | without CID22 (not corrected) | |
|---|---|---|---|---|---|---|
| Y1 | TOPIQ, anchor afterwards − in the training | +.0412 [.0275, .0523] | .0016 | +.047, +.042, +.035 | +.0089 [.0012, .0146] | confirmed |
| Y2 | ConvNeXt, the same | +.0162 [.0083, .0240] | .0016 | +.017, +.012, +.020 | +.0036 [−.0023, .0088] | confirmed |
| Y3 | TOPIQ, anchor in the training − usual | +.0083 [.0011, .0150] | .023 | +.001, +.004, +.020 | +.0159 [.0118, .0203] | confirmed |
| Y4 | ConvNeXt, the same | +.0465 [.0377, .0528] | .0016 | +.040, +.056, +.044 | +.0247 [.0185, .0294] | confirmed |

Afterwards − in the training per database: above 0 with its interval for both networks on LIVE, CSIQ, VCL@FER and CID22 (TOPIQ +.268, ConvNeXt +.105); no clear difference on TID2013, KADID-10k, LIVE Multiply Distorted and CID:IQ.

**Reading by the rules fixed before.** The paper recommends the anchor afterwards: it is better in the mean, needs no new training, and on no database is the training with the anchor clearly better. It says that much of the advantage comes from CID22, and that without it the advantage is small for TOPIQ and not clear for ConvNeXt. The result agrees with the argument (wrong pool levels go into s(R, R) and are removed with it), but does not prove it.
