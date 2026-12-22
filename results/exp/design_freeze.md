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
