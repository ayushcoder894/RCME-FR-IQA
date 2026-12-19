"""Quick feature-set diagnostic: python diag.py <db> [n_splits] [head]
Fits a single fast head (default CatBoost, with dense meta-features) per feature set on the
same reference-disjoint splits and prints mean SROCC/PLCC. Used to decide which groups help.
Note: the shipped results/exp/diag_*.json are development runs made before `views={}` was added here, so they may
include the six view heads. The feature ablation in the paper comes from abl_feat.py, not from these files."""
import os
import sys
import time
import json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from run_exp import load, splits, metrics, OUT
from model import RCME

SETS = {
    '+col': ('pix', 'dfr', 'nr', 'clip', 'dino', 'col'),
    '+col+err': ('pix', 'dfr', 'nr', 'clip', 'dino', 'col', 'err'),
    'all8': ('pix', 'dfr', 'nr', 'clip', 'dino', 'col', 'err', 'vgg'),
}

if __name__ == '__main__':
    db = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    head = sys.argv[3] if len(sys.argv) > 3 else 'CatBoost'
    data = load(db)
    sp = splits(data, n)
    out = {}
    for k, g in SETS.items():
        t = time.time()
        r = []
        for i, (tr, te) in enumerate(sp):
            m = RCME(groups=g, heads=[head], views={}, fusion='mean', seed=i).fit(data, tr)
            r.append(metrics(m.predict(data, te), data['y'][te], mapped=True))
        s = np.mean([x['srocc'] for x in r]); p = np.mean([x['plcc'] for x in r])
        out[k] = dict(srocc=float(s), plcc=float(p), per_split=[x['srocc'] for x in r])
        print(f'{db:9s} {k:12s} SROCC {s:.4f} PLCC {p:.4f}  ({time.time() - t:.0f}s)', flush=True)
    json.dump(out, open(os.path.join(OUT, f'diag_{db}_{head}.json'), 'w'), indent=1)
