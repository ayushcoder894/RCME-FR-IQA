"""Fit RCME once per split and score several fusion rules on identical predictions.
python cmp_fusion.py <db> <n_splits> [views=1]"""
import os
import sys
import json
import time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from run_exp import load, splits, metrics, OUT
from model import RCME, VIEWS

if __name__ == '__main__':
    db, n = sys.argv[1], int(sys.argv[2])
    use_views = (sys.argv[3] if len(sys.argv) > 3 else '1') == '1'
    data = load(db)
    res = {}
    for i, (tr, te) in enumerate(splits(data, n)):
        t = time.time()
        m = RCME(seed=i, views=VIEWS if use_views else {}).fit(data, tr)
        _, P = m.predict(data, te, return_heads=True)
        y, yt = data['y'][tr], data['y'][te]
        mu, sd = m.oof.mean(0), m.oof.std(0) + 1e-8
        Pz = (P - mu) / sd
        names = m.l1['names']
        boost = np.array([nm in ('CatBoost', 'XGBoost', 'LightGBM') or nm.startswith(('CB:', 'XGBoost:')) for nm in names])
        rules = {
            'uniform': np.ones(len(names)) / len(names),
            'slsqp': m._opt_weights(m.oof, y),
            'greedy': m._greedy_weights(m.oof, y),
            'greedy_noviews': m._greedy_weights(m.oof, y, mask=np.array([':' not in nm for nm in names])),
            'uniform_boost': boost / boost.sum(),
        }
        oof_sc = [0.6 * metrics(m.oof[:, j], y)['srocc'] + 0.4 * metrics(m.oof[:, j], y)['plcc'] for j in range(len(names))]
        rules['best_oof_single'] = np.eye(len(names))[int(np.argmax(oof_sc))]
        for r, w in rules.items():
            mt = metrics(Pz @ w, yt, mapped=True)
            res.setdefault(r, []).append(mt)
        res.setdefault('weights_greedy', []).append(dict(zip(names, np.round(rules['greedy'], 3).tolist())))
        np.savez(os.path.join(OUT, f'preds_{db}{os.environ.get("EXP_TAG", "")}_s{i}.npz'), oof=m.oof, P=P, ytr=y, yte=yt,
                 gtr=data['groups'][tr], names=np.array(names))
        print(f'split {i} ({time.time() - t:.0f}s): ' + '  '.join(f'{r} {res[r][-1]["srocc"]:.4f}' for r in rules), flush=True)
    for r in [k for k in res if k != 'weights_greedy']:
        print(f'{db} {r:16s} SROCC {np.mean([x["srocc"] for x in res[r]]):.4f} PLCC {np.mean([x["plcc"] for x in res[r]]):.4f}', flush=True)
    json.dump(res, open(os.path.join(OUT, f'fusion_{db}{os.environ.get("EXP_TAG", "")}.json'), 'w'), indent=1)
