#!/bin/bash
# Environment and data on the server. Can be started again: finished parts are skipped.   bash code/server/setup.sh [env|data|check|all]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
what="${1:-all}"
cd "$RCME_ROOT"

if [ "$what" = env ] || [ "$what" = all ]; then
  [ -x "$UV_INSTALL_DIR/uv" ] || curl -LsSf https://astral.sh/uv/install.sh | sh
  [ -x "$PY" ] || uv venv --python 3.11 "$VENV"
  uv pip install --python "$PY" torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
  uv pip install --python "$PY" -r requirements.txt
  # opencv-python needs libGL, which containers often lack; the headless build of the same version has the same functions
  "$PY" -c "import cv2" 2>/dev/null || { uv pip uninstall --python "$PY" opencv-python; uv pip install --python "$PY" --reinstall opencv-python-headless==4.12.0.88; }
  "$PY" -c "import torch, cv2, pyiqa; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))"
  echo "ENV DONE"
fi

if [ "$what" = data ] || [ "$what" = all ]; then
  # the public copies that were used on the laptop as well, checked by SHA-256
  base=https://huggingface.co/datasets/chaofengc/IQA-PyTorch-Datasets/resolve/main
  while read -r file dir sum; do
    [ -e "$IQA_DATA/.ok_$file" ] && { echo "$file: ready"; continue; }
    echo "$sum  $IQA_DATA/$file" | sha256sum -c --status - 2>/dev/null || curl -sSL --fail --retry 5 -C - -o "$IQA_DATA/$file" "$base/$file"
    echo "$sum  $IQA_DATA/$file" | sha256sum -c -
    tar xf "$IQA_DATA/$file" -C "$IQA_DATA" --no-same-owner
    [ -d "$IQA_DATA/$dir" ] || { echo "$dir is missing after unpacking $file"; exit 1; }
    rm -- "${IQA_DATA:?}/${file:?}"  # the archive only; the disk is shared and nearly full
    touch "$IQA_DATA/.ok_$file"
  done <<'LIST'
csiq.tgz CSIQ e34c372c98e751c5490dadeb536e37666296b6c4f651df30cc04c0547ffee5b0
live.tgz LIVEIQA_release2 0c23e0ba0d503dd7bfc3d5588fc3e94672e381759881e497c41ca814aa4d9d8f
tid2013.tgz tid2013 ac92094b1469ec0dff181a553b8c84302606ba99f81e38652532cadac886d735
kadid10k.tgz kadid10k 841396f9237e68c8e6614d5dc907a8fd83d4f403cce89ee2c14524406405b14a
pipal.tar PIPAL 6bcb713ba0f9ad9ff6c11fc4c680ec88e633a674d16dc9d0700786d24b40f6b4
LIST
  echo "DATA DONE"
fi

if [ "$what" = check ] || [ "$what" = all ]; then
  # row counts and existence of every image file; no rating is printed
  "$PY" - <<'PYEOF'
import os, sys
sys.path.insert(0, 'code')
import poolfr
want = dict(csiq=866, live=779, tid2013=3000, kadid10k=10125, pipal=22968)
for k, n in want.items():
    its = poolfr.load_db(k)
    gone = [p for i in its for p in (i['dist'], i['ref']) if not os.path.exists(p)]
    print(f'{k}: {len(its)} rows, {len({i["ref_id"] for i in its})} references, {len(gone)} files missing', gone[:3], flush=True)
    assert len(its) == n and not gone
PYEOF
  "$PY" code/poolfr.py selftest
  "$PY" code/poolfr.py selftest topiq
  "$PY" code/final_tests.py selftest
  echo "CHECK DONE"
fi
