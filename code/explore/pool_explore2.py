"""Exploration on the PIPAL TRAINING set only (198 references after the overlap removal). No validation label is read."""
import numpy as np, pickle, warnings
from scipy.stats import spearmanr, rankdata
warnings.filterwarnings('ignore')
d = pickle.load(open('results/features/pipal.pkl', 'rb'))
X = np.asarray(d['X'], float); y = np.asarray(d['y'], float); g = np.asarray(d['groups']); names = list(d['names'])
ug = np.unique(g)
def tf(p, mode):
    q = p.copy()
    for u in ug:
        m = g == u
        if mode == 'centre': q[m] -= q[m].mean()
        elif mode == 'z': q[m] = (q[m] - q[m].mean()) / (q[m].std() + 1e-12)
        elif mode == 'rank': q[m] = (rankdata(q[m]) - 0.5) / m.sum()
    return q
gm = np.array([y[g == u].mean() for u in ug]); print(f'label SD {y.std():.1f}; SD of per-reference means {gm.std():.2f}; ratio {gm.std()/y.std():.3f}')
print(f'{"feature":20s} {"raw":>7s} {"centre":>7s} {"z":>7s} {"rank":>7s} {"within":>7s}')
rows = []
for j, n in enumerate(names):
    x = X[:, j]
    if not np.isfinite(x).all(): x = np.nan_to_num(x)
    raw = spearmanr(x, y)[0]; s = np.sign(raw) if raw != 0 else 1
    rows.append((n, abs(raw), s * spearmanr(tf(x, 'centre'), y)[0], s * spearmanr(tf(x, 'z'), y)[0], s * spearmanr(tf(x, 'rank'), y)[0],
                 s * np.mean([spearmanr(x[g == u], y[g == u])[0] for u in ug])))
rows.sort(key=lambda r: -r[1])
for r in rows[:28]: print(f'{r[0]:20s} {r[1]:7.4f} {r[2]:7.4f} {r[3]:7.4f} {r[4]:7.4f} {r[5]:7.4f}')
a = np.array([r[1:] for r in rows]); top = a[:20]
print('mean gain over the 20 best features: centre %+.4f  z %+.4f  rank %+.4f ; mean (within - raw) %+.4f' % tuple((top[:, k] - top[:, 0]).mean() for k in (1, 2, 3, 4)))
