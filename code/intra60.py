"""Intra-database results with the training share used by most published FR-IQA models (6:2:2 protocol):
python intra60.py <db1,db2,...> [n_splits] [--fresh]   -> results/exp/intra60_<db>.json (resumes unless --fresh)
Same test references as `run_exp.py intra`, but only 60 % of all references are used for training (a random
75 % of the training references of each split). The remaining 20 % are discarded, not used for validation."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_exp import load, splits, metrics, summary, OUT
from model import RCME


def train60(tr, groups, i):
    """Training rows of outer split i reduced to 60 % of all references."""
    k = int(round(0.6 * len(np.unique(groups))))
    keep = set(np.random.RandomState(1000 + i).choice(np.unique(groups[tr]), k, replace=False))
    return tr[np.array([x in keep for x in groups[tr]])], k


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if a != '--fresh']
    n = int(args[1]) if len(args) > 1 else 10
    for db in args[0].split(','):
        data = load(db)
        g = data['groups']
        path = os.path.join(OUT, f'intra60_{db}.json')
        res = json.load(open(path))['splits'] if os.path.exists(path) and '--fresh' not in sys.argv else []
        for i, (tr, te) in enumerate(splits(data, n)):
            if i < len(res):
                continue
            t = time.time()
            tr60, k = train60(tr, g, i)
            assert not set(g[tr60]) & set(g[te])
            m = RCME(seed=i).fit(data, tr60)
            p, P = m.predict(data, te, return_heads=True)
            np.savez(os.path.join(OUT, 'preds', f'intra60_{db}_s{i}.npz'), oof=m.oof, P=P, ytr=m.oof_y, gtr=m.oof_g,
                     yte=data['y'][te], te=te, names=np.array(m.l1['names']))  # lets stack_net.py add further heads
            r = metrics(p, data['y'][te], mapped=True)
            r.update(n_train_refs=k, n_test_refs=len(np.unique(g[te])), pred=np.round(p, 5).tolist(), test_idx=te.tolist())
            res.append(r)
            json.dump(dict(summary=summary(res), splits=res), open(path, 'w'), indent=1)
            print(f'{db} split {i}: {k} training refs  SROCC {r["srocc"]:.4f} PLCC {r["plcc"]:.4f} ({time.time() - t:.0f}s)', flush=True)
        print(db, 'SUMMARY', summary(res), flush=True)
