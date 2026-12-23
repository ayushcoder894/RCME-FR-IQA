"""E22b (design record, entry of 2026-12-23 on pool-relative ratings): transfer from KADID-10k in pool mode.
python code/pool_transfer.py        (CPU, no fit; uses the predictions stored in results/exp/cross_heads/)

Pair mode: the stored prediction of each (reference, distorted) pair, as scored before. Pool mode: the same predictions after a
statistic of the pool (all distorted versions of the same reference in the target database) is removed: the pool mean (main form),
the pool z-score, or the rank inside the pool. No rating enters a prediction. TID2013 is pool-relative by its rating procedure;
LIVE and CSIQ are not and serve as controls. Output: results/exp/stage9/pool_transfer.json"""
import os
import sys
import json
import numpy as np

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import spearmanr, rankdata
from run_exp import load, OUT

HEADS = ['tabpfn', 'tabicl', 'net-e6-c320-f2', 'fr-cnxt-e6-c320', 'fr-dinos-e6-c320']
TG = ['tid2013', 'live', 'csiq']
D = os.path.join(OUT, 'cross_heads')


def pool(p, g, mode):
    q = np.asarray(p, float).copy()
    for u in np.unique(g):
        m = g == u
        if mode == 'centre':
            q[m] -= q[m].mean()
        elif mode == 'z':
            q[m] = (q[m] - q[m].mean()) / (q[m].std() + 1e-12)
        elif mode == 'rank':
            q[m] = (rankdata(q[m]) - 0.5) / m.sum()
    return q


def sr(p, y):
    return float(spearmanr(p, y)[0])


def row(p, y, g):
    return dict(pair=sr(p, y), centre=sr(pool(p, g, 'centre'), y), z=sr(pool(p, g, 'z'), y), rank=sr(pool(p, g, 'rank'), y),
                within=float(np.mean([spearmanr(p[g == u], y[g == u])[0] for u in np.unique(g)])))


def boot(p, y, g, n=2000, seed=0):
    """Whole pools are resampled, so the pool statistics stay those of the real pools."""
    rng, ug = np.random.RandomState(seed), np.unique(g)
    idx, pc = {u: np.where(g == u)[0] for u in ug}, pool(p, g, 'centre')
    d = []
    for _ in range(n):
        r = np.concatenate([idx[u] for u in rng.choice(ug, len(ug), replace=True)])
        d.append(sr(pc[r], y[r]) - sr(p[r], y[r]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


if __name__ == '__main__':
    Q = {h: np.load(os.path.join(D, f'{h}.npz')) for h in HEADS}
    old = json.load(open(os.path.join(OUT, 'crossnet_kadid10k.json')))['targets']
    src = load('kadid10k')

    def z(v, ref):
        return (v - ref.mean(0)) / ref.std(0)

    def fused(key, names):  # as cross_net.py combine: equal-weight mean of the heads, standardised with KADID-10k out-of-fold statistics
        return np.mean([z(Q[h][key], Q[h]['oof']) for h in names], 0)

    res = {}
    for t in TG:
        d = load(t)
        y, g = np.asarray(d['y'], float), np.asarray(d['groups'])
        gm = np.array([y[g == u].mean() for u in np.unique(g)])
        R = dict(n=len(y), references=len(np.unique(g)), heads={}, features={})
        for name, hs in [(h, [h]) for h in HEADS] + [('RCME-X', HEADS)]:
            p = fused(t, hs)
            R['heads'][name] = row(p, y, g)
            ref = old[t]['srocc'] if name == 'RCME-X' else old[t]['heads'][name]['srocc']
            assert abs(R['heads'][name]['pair'] - ref) < 1e-9, (t, name, R['heads'][name]['pair'], ref)  # same pair-mode number as stored before
            if t == 'tid2013':
                R['heads'][name]['ci95_centre_minus_pair'] = boot(p, y, g)
        for j, n in enumerate(d['names']):
            if n.startswith('pix_') or n.startswith('dfr_'):
                s = np.sign(spearmanr(np.nan_to_num(src['X'][:, list(src['names']).index(n)]), src['y'])[0])  # direction from KADID-10k only
                R['features'][n] = row(s * np.nan_to_num(np.asarray(d['X'][:, j], float)), y, g)
        res[t] = R
        print(f'--- KADID-10k -> {t} ({R["references"]} references, {R["n"]} images)')
        for k, v in list(R['heads'].items()) + list(R['features'].items()):
            ci = v.get('ci95_centre_minus_pair')
            print(f'{k:20s} pair {v["pair"]:.4f} | pool mean removed {v["centre"]:.4f} ({v["centre"] - v["pair"]:+.4f}{f", 95 % interval {ci[0]:+.4f} to {ci[1]:+.4f}" if ci else ""}) | z {v["z"]:.4f} | rank {v["rank"]:.4f} | mean within reference {v["within"]:.4f}')
    os.makedirs(os.path.join(OUT, 'stage9'), exist_ok=True)
    json.dump(res, open(os.path.join(OUT, 'stage9', 'pool_transfer.json'), 'w'), indent=1)
    print('POOL TRANSFER FINISHED')
