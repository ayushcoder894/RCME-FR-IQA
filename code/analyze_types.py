"""Per-distortion-type error analysis: python analyze_types.py <db> [groups,comma] [n_splits]
Pools test predictions of a single CatBoost head over reference-disjoint splits and reports,
per distortion type, the SROCC within the type and the mean signed residual (in units of the
score std), to locate where the model is weak."""
import os
import sys
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
from run_exp import load, splits
from model import RCME

if __name__ == '__main__':
    db = sys.argv[1]
    groups = tuple(sys.argv[2].split(',')) if len(sys.argv) > 2 else ('pix', 'dfr', 'nr', 'clip', 'dino', 'col')
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    data = load(db)
    y, dt = data['y'], data['dtype']
    P = np.full(len(y), np.nan)
    sp = splits(data, n)
    cover = np.zeros(len(y))
    acc = np.zeros(len(y))
    for i, (tr, te) in enumerate(sp):
        m = RCME(groups=groups, heads=['CatBoost'], views={}, fusion='mean', seed=i).fit(data, tr)
        acc[te] += m.predict(data, te)
        cover[te] += 1
    ok = cover > 0
    P[ok] = acc[ok] / cover[ok]
    ys = y.std()
    print(f'{db} pooled SROCC over covered rows: {spearmanr(P[ok], y[ok])[0]:.4f}  (covered {ok.sum()}/{len(y)})')
    rows = []
    for t in np.unique(dt):
        mk = ok & (dt == t)
        if mk.sum() < 5:
            continue
        rows.append((t, spearmanr(P[mk], y[mk])[0], np.mean(P[mk] - y[mk]) / ys, np.mean(np.abs(P[mk] - y[mk])) / ys, mk.sum()))
    rows.sort(key=lambda r: -r[3])
    print(f'{"type":12s} {"SROCC":>7s} {"bias/sd":>8s} {"MAE/sd":>7s} {"n":>5s}')
    for t, s, b, a, k in rows:
        print(f'{str(t):12s} {s:7.3f} {b:8.3f} {a:7.3f} {k:5d}')
