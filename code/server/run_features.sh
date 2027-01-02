#!/bin/bash
# Final tests F3 and F4 on the server (protocols: results/exp/design_freeze.md). Each step can be started again; finished parts are kept.
# bash code/server/run_features.sh env     separate environment with TabPFN (the one of the networks is not changed)
# bash code/server/run_features.sh f3      checks, choice of the setting on KADID-10k, all fits; nothing is scored on LIVE, CSIQ, TID2013
# bash code/server/run_features.sh score   scores F3 once
# bash code/server/run_features.sh f4prep  five metrics on KADID-10k (GPU) and the check of this machine on 100 CSIQ pairs; no rating
# bash code/server/run_features.sh f4      the measurement F4, once (CPU); needs the scores of F1, F2 and F3
# bash code/server/run_features.sh f5      self-test, AHIQ on four databases (GPU), feature models fitted on TID2013 (GPU); nothing is scored
# bash code/server/run_features.sh f5score scores F5 once, after run_f5.sh is complete as well
# bash code/server/run_features.sh f6      external check on the JOD scale of TID2013, once (CPU); needs the scores of F1 to F3
# bash code/server/run_features.sh f7      trees of the controlled experiment F7 (CPU); f7score scores F7 once, after run_f7.sh as well
# bash code/server/run_features.sh f8score scores F8 once, after run_f8.sh
# bash code/server/run_features.sh f9score scores F9 once, after run_f9.sh
# bash code/server/run_features.sh f10livem   LIVE Multiply Distorted: download, check of the images, network scores (GPU); nothing is scored
# bash code/server/run_features.sh f10vclfer  the same for VCL@FER, after its owner-approved download into $IQA_DATA/vclfer/vcl_fer
# bash code/server/run_features.sh f10trees   tree models (CPU), after both; f10score scores F10 once
# bash code/server/run_features.sh f11score scores F11 once, after run_f11.sh
# bash code/server/run_features.sh f12data unpacks the two databases of F12, f12nets computes the network scores (GPU), f12score scores F12 once
# bash code/server/run_features.sh f13score scores F13 once (stored scores only); f14score scores F14 once, after run_f14.sh
# bash code/server/run_features.sh f16score scores F16 once (stored scores only); f15score scores F15 once, after run_f15.sh
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$RCME_ROOT"
V2="$RCME_HOME/venv_tab" P2="$RCME_HOME/venv_tab/bin/python"
case "${1:-}" in
  env)
    [ -x "$P2" ] || uv venv --python 3.11 "$V2"
    uv pip install --python "$P2" torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
    uv pip install --python "$P2" -r requirements.txt
    "$P2" -c "import cv2" 2>/dev/null || { uv pip uninstall --python "$P2" opencv-python; uv pip install --python "$P2" --reinstall opencv-python-headless==4.12.0.88; }
    uv pip install --python "$P2" --no-deps tabpfn==2.1.0
    TABPFN_DISABLE_TELEMETRY=1 "$P2" -c "import torch, tabpfn, sklearn; assert torch.cuda.is_available(); print('tabpfn', tabpfn.__version__, 'sklearn', sklearn.__version__)"
    echo "ENV DONE" ;;
  f3) "$P2" code/feature_model.py selftest; "$P2" code/feature_model.py check; "$P2" code/feature_model.py dev; "$P2" code/feature_model.py fit ;;
  score) "$P2" code/feature_model.py score 2>&1 | tee "$RCME_HOME/logs/f3_tests.log" ;;
  f4prep) "$PY" code/pool_effect.py selftest; "$PY" code/pool_effect.py directions
    "$PY" code/extract_more.py csiq 100
    "$PY" code/extract_more.py kadid10k || echo "extract_more.py stopped at its check of finite values (VIF of reference I23); the parts are saved and pool_effect.py mor goes on"
    "$PY" code/pool_effect.py mor ;;
  f4) OMP_NUM_THREADS=1 "$PY" code/pool_effect.py run 2>&1 | tee "$RCME_HOME/logs/f4_pool_effect.log" ;;
  f5) "$PY" code/replication.py selftest; "$P2" code/replication.py features; "$PY" code/replication.py ahiq ;;
  f5score) "$PY" code/replication.py score 2>&1 | tee "$RCME_HOME/logs/f5_tests.log" ;;
  f6) "$PY" code/jod_check.py selftest; "$PY" code/jod_check.py get; "$PY" code/jod_check.py run 2>&1 | tee "$RCME_HOME/logs/f6_jod.log" ;;
  f7) "$PY" code/dose.py selftest; "$PY" code/dose.py features ;;
  f7score) "$PY" code/dose.py score 2>&1 | tee "$RCME_HOME/logs/f7_tests.log" ;;
  f8score) "$PY" code/halves.py selftest; "$PY" code/halves.py score 2>&1 | tee "$RCME_HOME/logs/f8_tests.log" ;;
  f9score) "$PY" code/photos.py selftest; "$PY" code/photos.py score 2>&1 | tee "$RCME_HOME/logs/f9_tests.log" ;;
  f10livem)
    f="$IQA_DATA/livem.tgz" sum=ee5abefa71520522494d5d9f4c1d7bac17b14b1ffc46f108420120aebadecec0
    if [ ! -d "$IQA_DATA/livem" ]; then
      curl -sSL --fail --retry 5 -C - -o "$f" https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets/resolve/main/livem.tgz
      echo "$sum  $f" | sha256sum -c -
      tar xf "$f" -C "$IQA_DATA" --no-same-owner && mv "$IQA_DATA/LIVEmultidistortiondatabase" "$IQA_DATA/livem" && rm -- "$f"
    fi
    "$PY" code/reserve.py selftest; "$PY" code/reserve.py nets livem ;;
  f10vclfer) mkdir -p results/labels; "$PY" code/strip_labels.py --labels; "$PY" code/reserve.py nets vclfer ;;
  f10trees) "$P2" code/reserve.py trees ;;
  f10score) "$PY" code/reserve.py score 2>&1 | tee "$RCME_HOME/logs/f10_tests.log" ;;
  f11score) "$PY" code/alternatives.py selftest; "$PY" code/alternatives.py score 2>&1 | tee "$RCME_HOME/logs/f11_tests.log" ;;
  f12data)
    for d in cid22:CID22_validation_set.zip:ab358e9b3589002d51f27e9d89475af445fd2edf545ec58312c99da9433d1381 cidiq:CIDIQ.zip:331ec284c7c62d14830f6a221bc0f1377c8e5a1786a8fda20ec45491cfe2c6e6; do
      IFS=: read -r db zip sum <<< "$d"
      echo "$sum  $IQA_DATA/raw_f12/$zip" | sha256sum -c -
      [ -d "$IQA_DATA/$db" ] || { mkdir -p "$IQA_DATA/$db.part"; "$PY" -I -c 'import sys,zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])' "$IQA_DATA/raw_f12/$zip" "$IQA_DATA/$db.part"; mv "$IQA_DATA/$db.part" "$IQA_DATA/$db"; }
    done ;;
  f12nets) for db in cidiq cid22; do "$PY" code/fresh.py nets "$db"; done 2>&1 | tee -a "$RCME_HOME/logs/f12_nets.log" ;;
  f12score) "$PY" code/fresh.py selftest; "$PY" code/fresh.py score 2>&1 | tee "$RCME_HOME/logs/f12_tests.log" ;;
  f13score|f14score|f15score|f16score) n="${1:1:2}"; "$PY" code/explain.py selftest; "$PY" code/explain.py "score$n" 2>&1 | tee "$RCME_HOME/logs/f${n}_tests.log" ;;
  *) echo "usage: run_features.sh env|f3|score|f4prep|f4|f5|f5score|f6|f7|f7score|f8score|f9score|f10livem|f10vclfer|f10trees|f10score|f11score|f12data|f12nets|f12score|f13score|f14score|f15score|f16score"; exit 1 ;;
esac
