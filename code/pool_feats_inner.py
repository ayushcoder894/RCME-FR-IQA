"""Pilot P2 of the pool-relative line of work (inner folds only): python pool_feats_inner.py <db,db,...> [n_splits=10]
Run with the TabPFN environment. Question: does FF-TabPFN gain when every feature is also given relative to its pool?

For each outer split only the training references are used. On the same three reference-disjoint inner folds and with the same
seeds as tabpfn_head.py, TabPFN predicts the held-out fold from the 119 features plus their pool z-scores (the pool of a row = all
distorted versions of its reference in the database; no rating enters these copies). The stored column tabpfn-base (119 features,
same folds) is the comparison. Test references are neither predicted nor scored.
Output: results/exp/stage9/pool_feats_inner.json and pool_feats_inner_<db>.npz (predictions only)."""
import os
import sys
import json
import time
import numpy as np

os.environ.setdefault('TABPFN_DISABLE_TELEMETRY', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from run_exp import load, splits, OUT
from model import select
from tabpfn_head import fit_predict

GROUPS = 'pix+dfr+nr+clip+dino+col+err'.split('+')


def pool_stat(A, g, fn):
    out = np.zeros_like(A, dtype=float)
    for u in np.unique(g):
        m = g == u
        out[m] = fn(A[m])
    return out


def sr(p, y):
    return float(spearmanr(p, y)[0])


if __name__ == '__main__':
    dbs, ns = sys.argv[1].split(','), int(sys.argv[2]) if len(sys.argv) > 2 else 10
    path = os.path.join(OUT, 'stage9', 'pool_feats_inner.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    res = json.load(open(path)) if os.path.exists(path) else {}
    for db in dbs:
        data = load(db)
        cols, _ = select(data, GROUPS)
        X, y, g = np.asarray(data['X'][:, cols], float), np.asarray(data['y'], float), np.asarray(data['groups'])
        Xz = pool_stat(X, g, lambda a: (a - a.mean(0)) / (a.std(0) + 1e-9))
        XX = np.hstack([X, Xz])
        rows, keep = [], {}
        for s, (tr, te) in enumerate(splits(data, 10)[:ns]):
            t = time.time()
            base = np.load(os.path.join(OUT, 'preds_net', f'{db}_tabpfn-base_s{s}.npz'))
            assert np.array_equal(base['tr'], tr)
            oof = np.full(len(tr), np.nan)
            for p, q in GroupKFold(3).split(tr, groups=g[tr]):
                oof[q] = fit_predict(XX[tr[p]], y[tr[p]], XX[tr[q]], s)
            c = lambda v: v - pool_stat(v[:, None], g[tr], lambda a: a.mean(0))[:, 0]
            r = dict(split=s, base=sr(base['oof'], y[tr]), base_centred=sr(c(base['oof']), y[tr]), pool_feats=sr(oof, y[tr]), pool_feats_centred=sr(c(oof), y[tr]))
            rows.append(r); keep[f'oof{s}'] = oof
            print(f'{db} split {s}: 119 features {r["base"]:.4f} (pool mean of predictions removed {r["base_centred"]:.4f}) | with pool z-scores {r["pool_feats"]:.4f} ({r["pool_feats_centred"]:.4f})  {time.time() - t:.0f}s', flush=True)
            res[db] = dict(splits=rows, mean={k: float(np.mean([x[k] for x in rows])) for k in rows[0] if k != 'split'},
                           wins=int(sum(x['pool_feats'] > x['base'] for x in rows)))
            json.dump(res, open(path, 'w'), indent=1)
            np.savez(os.path.join(OUT, 'stage9', f'pool_feats_inner_{db}.npz'), **keep)
        print(f'{db}: mean over {len(rows)} splits', json.dumps(res[db]['mean']), 'wins', res[db]['wins'], flush=True)
    print('POOL FEATS INNER FINISHED', flush=True)
