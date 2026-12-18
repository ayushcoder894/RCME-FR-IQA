"""Fusion-rule ablation from saved per-split predictions (no refitting):
python refuse.py <db1,db2,...>
For each split, the same fitted heads are combined with different rules whose weights are
estimated on the reference-disjoint inner OOF predictions only; the test split is used once."""
import os
import sys
import glob
import json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from run_exp import metrics, OUT
from model import RCME

RULES = ['bagged greedy (RCME)', 'greedy', 'SLSQP (bounded)', 'uniform', 'uniform, no view heads', 'best single head (OOF)',
         'bagged greedy, no view heads', 'bagged greedy, no RankMLP']


def weights(rule, oof, y, g, names, seed):
    m = RCME(seed=seed)
    noview = np.array([':' not in n for n in names])
    K = len(names)
    if rule == 'bagged greedy (RCME)':
        return m._bagged_greedy_weights(oof, y, g)
    if rule == 'greedy':
        return m._greedy_weights(oof, y)
    if rule == 'SLSQP (bounded)':
        return m._opt_weights(oof, y)
    if rule == 'uniform':
        return np.ones(K) / K
    if rule == 'uniform, no view heads':
        return noview / noview.sum()
    if rule == 'best single head (OOF)':
        sc = [0.6 * metrics(oof[:, j], y)['srocc'] + 0.4 * metrics(oof[:, j], y)['plcc'] for j in range(K)]
        return np.eye(K)[int(np.argmax(sc))]
    if rule == 'bagged greedy, no view heads':
        w = np.zeros(K)
        w[noview] = m._bagged_greedy_weights(oof[:, noview], y, g)
        return w
    if rule == 'bagged greedy, no RankMLP':
        keep = np.array([n != 'RankMLP' for n in names])
        w = np.zeros(K)
        w[keep] = m._bagged_greedy_weights(oof[:, keep], y, g)
        return w
    raise KeyError(rule)


if __name__ == '__main__':
    out = {}
    for db in sys.argv[1].split(','):
        files = sorted(glob.glob(os.path.join(OUT, 'preds', f'intra_{db}_s*.npz')), key=lambda f: int(f.split('_s')[-1][:-4]))
        res = {r: [] for r in RULES}
        for f in files:
            z = np.load(f)
            seed = int(f.split('_s')[-1][:-4])
            names = [str(n) for n in z['names']]
            mu, sd = z['oof'].mean(0), z['oof'].std(0) + 1e-8
            Pz = (z['P'] - mu) / sd
            for r in RULES:
                res[r].append(metrics(Pz @ weights(r, z['oof'], z['ytr'], z['gtr'], names, seed), z['yte'], mapped=True))
        out[db] = {r: dict(srocc=float(np.mean([x['srocc'] for x in v])), plcc=float(np.mean([x['plcc'] for x in v])), n=len(v))
                   for r, v in res.items() if v}
        for r, v in out[db].items():
            print(f'{db:9s} {r:30s} SROCC {v["srocc"]:.4f} PLCC {v["plcc"]:.4f} (n={v["n"]})', flush=True)
    path = os.path.join(OUT, 'fusion_ablation.json')
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(out)
    json.dump(old, open(path, 'w'), indent=1)
