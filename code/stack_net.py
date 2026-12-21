"""Final RCME ensemble: adds the TabPFN, TabICL, embedding or network heads to the 17 tabular heads: python stack_net.py <db> <tab_tag> <net_tag[,net_tag...]> [--final] [--train60]

Uses the saved inner out-of-fold predictions of the tabular heads (results/exp/preds/<tab_tag>_<db>_s<i>.npz) and of the network
heads (results/exp/preds_net/<db>_<net_tag>_s<i>.npz). Both use the same three reference-disjoint inner folds, and the fusion
weights are found by the same bagged ensemble selection on the training rows.
Without --final only training-reference scores are printed: the weights are chosen on two inner folds and scored on the third, so
that design choices can be compared without looking at test results. These scores are slightly optimistic (the heads that predict the two
fitting folds were trained on the third) and only meant for ranking designs. --final scores the test references and writes
results/exp/intranet_<db>.json; run it once, for the frozen configuration. --train60 uses the training rows of intra60.py and writes
intranet60_<db>.json. --out=<name> writes results/exp/<name>.json instead (for a second model of the same database)."""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.model_selection import GroupKFold
from run_exp import load, splits, metrics, summary, OUT
from model import RCME
from intra60 import train60


def columns(db, tab, nets, s, tr, te, y):
    z = np.load(os.path.join(OUT, 'preds', f'{tab}_{db}_s{s}.npz'))
    assert np.allclose(z['ytr'], y[tr])
    names, oof, P = [str(n) for n in z['names']], [z['oof']], [z['P']]
    for t in nets:
        q = np.load(os.path.join(OUT, 'preds_net', f'{db}_{t}_s{s}.npz'))
        assert np.array_equal(q['tr'], tr) and np.array_equal(q['te'], te) and np.isfinite(q['oof']).all(), (t, s)
        names.append(t); oof.append(q['oof'][:, None]); P.append(q['pte'][:, None])
    return names, np.hstack(oof), np.hstack(P), z['gtr']


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    final, t60 = '--final' in sys.argv, '--train60' in sys.argv
    out = next((x[6:] for x in sys.argv if x.startswith('--out=')), None)
    db, tab, nets = a[0], a[1], [t for t in a[2].split(',') if t] if len(a) > 2 else []
    data = load(db)
    y, res, dev, W = data['y'], [], [], []
    for s, (tr, te) in enumerate(splits(data, 10)):
        if t60:
            tr = train60(tr, data['groups'], s)[0]
        if not all(os.path.exists(os.path.join(OUT, 'preds_net', f'{db}_{t}_s{s}.npz')) for t in nets):
            continue
        names, oof, P, g = columns(db, tab, nets, s, tr, te, y)
        m, yt = RCME(seed=s), y[tr]
        Z = (oof - oof.mean(0)) / (oof.std(0) + 1e-8)
        f = [b for _, b in GroupKFold(3).split(oof, groups=g)]
        for k in range(3):
            o = np.concatenate([f[j] for j in range(3) if j != k])
            w = m._bagged_greedy_weights(oof[o], yt[o], g[o])
            dev.append(metrics(Z[f[k]] @ w, yt[f[k]], mapped=True))
        if final:
            w = m._bagged_greedy_weights(oof, yt, g)
            p = (P - oof.mean(0)) / (oof.std(0) + 1e-8) @ w
            assert np.isfinite(p).all()
            r = metrics(p, y[te], mapped=True)
            r.update(pred=np.round(p, 5).tolist(), test_idx=te.tolist(), weights=dict(zip(names, np.round(w, 4).tolist())))
            res.append(r); W.append(w)
    print(f'{db} {tab} + {nets}: inner-fold SROCC {np.mean([r["srocc"] for r in dev]):.4f} PLCC {np.mean([r["plcc"] for r in dev]):.4f} ({len(dev) // 3} splits)')
    if final:
        json.dump(dict(summary=summary(res), tab=tab, nets=nets, splits=res), open(os.path.join(OUT, (out or f'intranet{"60" if t60 else ""}_{db}') + '.json'), 'w'), indent=1)
        print(db, 'TEST', summary(res), '\nmean weights', dict(zip(names, np.round(np.mean(W, 0), 3))))
