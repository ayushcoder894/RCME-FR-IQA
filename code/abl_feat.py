"""Feature-group ablation with a single CatBoost head (with dense meta-features):
python abl_feat.py <db> [n_splits] [--fresh]   -> results/exp/ablate_feat_<db>.json
Configurations already in the output file are skipped (resume); --fresh recomputes all of them.
Isolates the contribution of each feature group from the ensemble; same splits as intra."""
import os
import sys
import time
import json
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from run_exp import load, splits, metrics, OUT
from model import RCME

SETS = {
    'pix': ('pix',),
    'pix+dfr': ('pix', 'dfr'),
    'pix+dfr+nr': ('pix', 'dfr', 'nr'),
    'clip+dino': ('clip', 'dino'),
    'challenge': ('pix', 'dfr', 'nr', 'clip', 'dino'),
    'all-clip': ('pix', 'dfr', 'nr', 'dino', 'col', 'err'),
    'all-dino': ('pix', 'dfr', 'nr', 'clip', 'col', 'err'),
    'all-col': ('pix', 'dfr', 'nr', 'clip', 'dino', 'err'),
    'all-err': ('pix', 'dfr', 'nr', 'clip', 'dino', 'col'),
    'all': ('pix', 'dfr', 'nr', 'clip', 'dino', 'col', 'err'),
    'all+vgg': ('pix', 'dfr', 'nr', 'clip', 'dino', 'col', 'err', 'vgg'),
    'all, no meta': ('pix', 'dfr', 'nr', 'clip', 'dino', 'col', 'err'),
}

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--fresh']
    db = args[0]
    n = int(args[1]) if len(args) > 1 else 10
    data = load(db)
    sp = splits(data, n)
    path = os.path.join(OUT, f'ablate_feat_{db}.json')
    out = json.load(open(path)) if os.path.exists(path) and '--fresh' not in sys.argv else {}
    for k, g in SETS.items():
        if k in out and out[k]['n'] >= n:
            continue
        t = time.time()
        r = []
        for i, (tr, te) in enumerate(sp):
            m = RCME(groups=g, heads=['CatBoost'], views={}, fusion='mean', use_meta=(k != 'all, no meta'), seed=i).fit(data, tr)
            r.append(metrics(m.predict(data, te), data['y'][te], mapped=True))
        out[k] = dict(srocc=float(np.mean([x['srocc'] for x in r])), plcc=float(np.mean([x['plcc'] for x in r])),
                      srocc_std=float(np.std([x['srocc'] for x in r])), n=len(r))
        json.dump(out, open(path, 'w'), indent=1)
        print(f'{db:9s} {k:14s} SROCC {out[k]["srocc"]:.4f} PLCC {out[k]["plcc"]:.4f}  ({time.time() - t:.0f}s)', flush=True)
