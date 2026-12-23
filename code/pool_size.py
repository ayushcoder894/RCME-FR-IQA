"""E23 (design record, entry of 2026-12-23 after pilot P1): how many versions of a reference does pool mode need?
python code/pool_size.py        (CPU, no fit; the predictions of E22b stored in results/exp/cross_heads/, target TID2013)

Each pool of 120 versions is cut at random into groups of k. The level of a group is the mean prediction of its k members.
plain:  p - m_group.     shrunk:  p - k / (k + kappa) * m_group     (a constant shift of all scores does not change a rank correlation)
kappa = within-pool variance / between-pool variance of the PREDICTIONS. Two estimates, no rating enters either:
'target' from the predictions on TID2013 (analysis of variance over the 25 pools), 'source' from the out-of-fold predictions on KADID-10k.
Control 'type': the group of an image is the five levels of its distortion type (k = 5, not a random part of the rated pool).
Output: results/exp/stage9/pool_size.json"""
import os
import sys
import json
import numpy as np

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import spearmanr
from run_exp import load, OUT

HEADS = ['tabpfn', 'tabicl', 'net-e6-c320-f2', 'fr-cnxt-e6-c320', 'fr-dinos-e6-c320']
KS = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 30, 40, 60, 120)
REP = 200
D = os.path.join(OUT, 'cross_heads')


def kappa(p, g):
    """Within-pool variance over between-pool variance of p (one-way analysis of variance, pools of any size)."""
    ug = np.unique(g)
    n = np.array([(g == u).sum() for u in ug])
    m = np.array([p[g == u].mean() for u in ug])
    w = sum(((p[g == u] - p[g == u].mean()) ** 2).sum() for u in ug) / (len(p) - len(ug))
    n0 = (len(p) - (n ** 2).sum() / len(p)) / (len(ug) - 1)
    b = ((n * (m - p.mean()) ** 2).sum() / (len(ug) - 1) - w) / n0
    return float(w / max(b, 1e-12)), float(w), float(b)


def sr(p, y):
    return float(spearmanr(p, y)[0])


if __name__ == '__main__':
    Q = {h: np.load(os.path.join(D, f'{h}.npz')) for h in HEADS}
    src, d = load('kadid10k'), load('tid2013')
    y, g = np.asarray(d['y'], float), np.asarray(d['groups'])
    gs = np.asarray(src['groups'])
    idx = [np.where(g == u)[0] for u in np.unique(g)]
    assert all(len(i) == 120 for i in idx)
    res = {}
    for name, hs in [(h, [h]) for h in HEADS] + [('RCME-X', HEADS)]:
        z = lambda key: np.mean([(Q[h][key] - Q[h]['oof'].mean(0)) / Q[h]['oof'].std(0) for h in hs], 0)
        p, oof = z('tid2013'), z('oof')
        kt, ks = kappa(p, g), kappa(oof, gs)
        full = p.copy()
        for i in idx:
            full[i] -= p[i].mean()
        R = dict(pair=sr(p, y), full_pool=sr(full, y), kappa_target=kt[0], kappa_source=ks[0], within_var=kt[1], between_var=kt[2], k={})
        rng = np.random.RandomState(0)
        for k in KS:
            out = {f: [] for f in ('plain', 'shrunk_target', 'shrunk_source')}
            for _ in range(REP):
                m = np.zeros(len(p))
                for i in idx:
                    grp = rng.permutation(i).reshape(-1, k)
                    m[grp] = p[grp].mean(1, keepdims=True)
                out['plain'].append(sr(p - m, y))
                out['shrunk_target'].append(sr(p - k / (k + kt[0]) * m, y))
                out['shrunk_source'].append(sr(p - k / (k + ks[0]) * m, y))
            R['k'][k] = {f: [float(np.mean(v)), float(np.std(v))] for f, v in out.items()}
        res[name] = R
        print(f'{name}: pair {R["pair"]:.4f}, whole pool {R["full_pool"]:.4f}; kappa from the TID2013 predictions {kt[0]:.1f}, from the KADID-10k out-of-fold predictions {ks[0]:.1f}')
        for k in KS:
            v = R['k'][k]
            print(f'   k {k:3d}: plain {v["plain"][0]:.4f} ({v["plain"][0] - R["pair"]:+.4f}) | shrunk, kappa of target {v["shrunk_target"][0]:.4f} ({v["shrunk_target"][0] - R["pair"]:+.4f})'
                  f' | shrunk, kappa of source {v["shrunk_source"][0]:.4f} ({v["shrunk_source"][0] - R["pair"]:+.4f})')
    # control: the five levels of one distortion type as the group (file names iXX_TT_L.bmp)
    try:
        from datasets import LOADERS
        its = LOADERS['tid2013']()
        typ = np.array([os.path.basename(i['dist']).split('_')[1] for i in its])
        assert len(typ) == len(y) and np.array_equal(np.array([i['ref_id'] for i in its]), g)
        for name, hs in [('tabpfn', ['tabpfn']), ('RCME-X', HEADS)]:
            p = np.mean([(Q[h]['tid2013'] - Q[h]['oof'].mean(0)) / Q[h]['oof'].std(0) for h in hs], 0)
            q = p.copy()
            for u in np.unique(g):
                for t in np.unique(typ):
                    m = (g == u) & (typ == t)
                    assert m.sum() == 5
                    q[m] -= p[m].mean()
            res[name]['type_groups'] = sr(q, y)
            print(f'{name}: groups = the five levels of one distortion type: {res[name]["type_groups"]:.4f} (pair {res[name]["pair"]:.4f})')
    except Exception as e:  # the control needs the file names; the main part does not
        print('control with type groups not computed:', repr(e))
    os.makedirs(os.path.join(OUT, 'stage9'), exist_ok=True)
    json.dump(res, open(os.path.join(OUT, 'stage9', 'pool_size.json'), 'w'), indent=1)
    print('POOL SIZE FINISHED')
