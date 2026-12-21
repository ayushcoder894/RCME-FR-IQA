"""TabICLv2 head: python tabicl_head.py cross | <db> <split,...|all> <group+...> [--inner-only] [--train60]

TabICLv2 (Qu et al., 2026, BSD licence) is a second pre-trained tabular transformer. Unlike TabPFN v2 it can take all KADID-10k rows
as context on an 8 GB GPU. Protocol and file formats equal those of tabpfn_head.py (intra-database) and cross_net.py (cross).
Needs tabicl==2.1.0 in a separate environment."""
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.model_selection import GroupKFold
from run_exp import load, splits, metrics, OUT
from model import select
from cooldown import cooldown

BASE = 'pix+dfr+nr+clip+dino+col+err'


def fit_predict(Xa, ya, Xb, seed, n_est=8):
    import torch
    from tabicl import TabICLRegressor
    torch.cuda.set_per_process_memory_fraction(0.8)
    out = []
    cooldown()
    m = TabICLRegressor(n_estimators=n_est, device='cuda', random_state=seed, batch_size=1 if len(Xa) > 2000 else 4, n_jobs=2).fit(Xa, ya)
    for i in range(0, len(Xb), 1500):
        cooldown()
        out.append(m.predict(Xb[i:i + 1500]))
    torch.cuda.empty_cache()
    return np.concatenate(out)


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    if a[0] == 'cross':
        src = load('kadid10k')
        c, _ = select(src, BASE.split('+'))
        X, y, g = src['X'][:, c], src['y'], src['groups']
        F, o = list(GroupKFold(3).split(y, groups=g)), dict(oof=np.zeros(len(y)))
        for p, q in F:
            o['oof'][q] = fit_predict(X[p], y[p], X[q], 0)
        for t in ('live', 'csiq', 'tid2013'):
            d = load(t)
            ct, _ = select(d, BASE.split('+'))
            assert [d['names'][i] for i in ct] == [src['names'][i] for i in c]
            o[t] = fit_predict(X, y, d['X'][:, ct], 0)  # labels of the target are not read
        os.makedirs(os.path.join(OUT, 'cross_heads'), exist_ok=True)
        np.savez(os.path.join(OUT, 'cross_heads', 'tabicl.npz'), **o)
        m = [metrics(o['oof'][q], y[q], mapped=True) for _, q in F]
        print(f'cross tabicl: KADID-10k out-of-fold {np.mean([r["srocc"] for r in m]):.4f}/{np.mean([r["plcc"] for r in m]):.4f}', flush=True)
        sys.exit()
    db, which, groups = a[0], a[1], a[2]
    inner_only, t60 = '--inner-only' in sys.argv, '--train60' in sys.argv
    d = load(db)
    c, _ = select(d, groups.split('+'))
    X, y, g = d['X'][:, c], d['y'], d['groups']
    tag = 'tabicl-' + {BASE: 'base', BASE + '+kad': 'kad'}.get(groups, groups.replace('+', '-')) + ('-t60' if t60 else '')
    for s, (tr, te) in enumerate(splits(d, 10)):
        if which != 'all' and s not in [int(x) for x in which.split(',')]:
            continue
        if t60:
            from intra60 import train60
            tr = train60(tr, g, s)[0]
        os.makedirs(os.path.join(OUT, 'preds_net'), exist_ok=True)
        path, t = os.path.join(OUT, 'preds_net', f'{db}_{tag}_s{s}.npz'), time.time()
        st = dict(np.load(path)) if os.path.exists(path) else dict(oof=np.full(len(tr), np.nan), pte=np.full(len(te), np.nan), tr=tr, te=te)
        F = list(GroupKFold(3).split(tr, groups=g[tr]))
        for p, q in F:
            if np.isnan(st['oof'][q]).any():
                st['oof'][q] = fit_predict(X[tr[p]], y[tr[p]], X[tr[q]], s)
        if not inner_only and np.isnan(st['pte']).any():
            st['pte'] = fit_predict(X[tr], y[tr], X[te], s)  # test labels are not used or scored here
        np.savez(path, **st)
        m = [metrics(st['oof'][q], y[tr[q]], mapped=True) for _, q in F]
        print(f'{db} {tag} split {s}: inner-fold SROCC {np.mean([r["srocc"] for r in m]):.4f} PLCC {np.mean([r["plcc"] for r in m]):.4f} ({time.time() - t:.0f}s)', flush=True)
    print('TABICL HEAD FINISHED', flush=True)
