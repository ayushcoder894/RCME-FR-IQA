"""Exploration, training side only (inner-fold predictions on training references; PIPAL training set).
No test split is scored here."""
import numpy as np, os, sys, pickle, warnings
from scipy.stats import spearmanr, rankdata
warnings.filterwarnings('ignore')
sys.path.insert(0, 'code'); os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import run_exp

def pool_tf(p, g, mode, lam=1.0):
    q = p.astype(float).copy()
    for u in np.unique(g):
        m = g == u
        if mode == 'centre': q[m] = q[m] - lam * q[m].mean()
        elif mode == 'z': q[m] = (q[m] - q[m].mean()) / (q[m].std() + 1e-12)
        elif mode == 'rank': q[m] = (rankdata(q[m]) - 0.5) / m.sum()
    return q
def within(p, y, g):
    return float(np.mean([spearmanr(p[g == u], y[g == u])[0] for u in np.unique(g)]))

print('PART 1: stored inner-fold predictions on training references (pooled SROCC over the training references of each split)')
for db in ['tid2013', 'kadid10k', 'csiq', 'live', 'vclfer']:
    d = run_exp.load(db); y = np.asarray(d['y'], float); g = np.asarray(d['groups']); sp = run_exp.splits(d, 10)
    for head in ['tabpfn-base', 'fs-cnxt-e6-c320']:
        rows = []
        for s in range(10):
            f = f'results/exp/preds_net/{db}_{head}_s{s}.npz'
            if not os.path.exists(f): continue
            z = np.load(f); tr = z['tr'].astype(int); p = z['oof']; ok = np.isfinite(p)
            gg, pp, yy = g[tr][ok], p[ok], y[tr][ok]
            r = [spearmanr(pp, yy)[0]]
            r += [spearmanr(pool_tf(pp, gg, 'centre', l), yy)[0] for l in (0.25, 0.5, 0.75, 1.0)]
            r += [spearmanr(pool_tf(pp, gg, 'z'), yy)[0], spearmanr(pool_tf(pp, gg, 'rank'), yy)[0], within(pp, yy, gg)]
            rows.append(r)
        if rows:
            m = np.mean(rows, 0)
            print(f'{db:9s} {head:16s} n={len(rows):2d} raw {m[0]:.4f} | lam .25 {m[1]:.4f} .5 {m[2]:.4f} .75 {m[3]:.4f} 1 {m[4]:.4f} | z {m[5]:.4f} | rank {m[6]:.4f} | mean within-ref {m[7]:.4f}')
