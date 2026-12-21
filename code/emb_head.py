"""Embedding head: python emb_head.py <db> <network tag,...> [--train60]

Support vector regression on the 128-dimensional embeddings (and the score) of the full-reference networks that fr_nets.py trained on
KADID-10k. One regressor per network, predictions averaged. The networks never see labels of <db>; the regressors use the same three
reference-disjoint inner folds as the other heads, and test labels are not read. Not available for KADID-10k.
Output: results/exp/preds_net/<db>_emb-<name>_s<i>.npz (same format as net_head.py)."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from run_exp import load, splits, metrics, OUT, ROOT


def networks(db, tags):
    """One matrix (embedding, score) per trained network."""
    H = []
    for t in tags:
        e = np.load(os.path.join(ROOT, 'results', 'features', f'fremb_{t}.npz'))
        z = np.load(os.path.join(ROOT, 'results', 'exp', 'cross_heads', f'fr-{t}.npz'))
        H += [np.column_stack([e[f'{db}{k}'], z[f'{db}{k}']]) for k in range(3) if f'{db}{k}' in e]
    return H


def fit_predict(H, y, a, b):
    m, s = y[a].mean(), y[a].std()
    return np.mean([make_pipeline(StandardScaler(), SVR(C=3, epsilon=0.05, gamma=0.25 / h.shape[1])).fit(h[a], (y[a] - m) / s).predict(h[b]) for h in H], 0) * s + m


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    db, tags, t60 = a[0], a[1].split(','), '--train60' in sys.argv
    assert db != 'kadid10k', 'the networks have seen KADID-10k labels'
    d = load(db)
    y, g, H = d['y'], d['groups'], networks(db, tags)
    name, R = 'emb-' + '+'.join(t.split('-')[0] for t in tags) + str(len(H)) + ('-t60' if t60 else ''), []
    for s, (tr, te) in enumerate(splits(d, 10)):
        if t60:
            from intra60 import train60
            tr = train60(tr, g, s)[0]
        os.makedirs(os.path.join(OUT, 'preds_net'), exist_ok=True)
        oof, F = np.zeros(len(tr)), list(GroupKFold(3).split(tr, groups=g[tr]))
        for p, q in F:
            oof[q] = fit_predict(H, y, tr[p], tr[q])
        np.savez(os.path.join(OUT, 'preds_net', f'{db}_{name}_s{s}.npz'), oof=oof, pte=fit_predict(H, y, tr, te), tr=tr, te=te)
        R.append([np.mean([metrics(oof[q], y[tr[q]], mapped=True)[k] for _, q in F]) for k in ('srocc', 'plcc')])
    print(f'{db} {name}: {len(H)} networks, inner-fold {np.mean(R, 0)[0]:.4f}/{np.mean(R, 0)[1]:.4f}', flush=True)
