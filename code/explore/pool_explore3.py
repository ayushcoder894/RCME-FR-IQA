"""Exploration on the PIPAL TRAINING set only: 5-fold cross-validation over the 198 training references.
Does knowledge of the pool help a TRAINED regressor on unseen references? No validation label is read."""
import numpy as np, pickle, warnings, time, sys
from scipy.stats import spearmanr, rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
warnings.filterwarnings('ignore')
d = pickle.load(open('results/features/pipal.pkl', 'rb'))
names = list(d['names']); keep = [j for j, n in enumerate(names) if n != 'dfr_topiq_pipal']
X = np.nan_to_num(np.asarray(d['X'], float)[:, keep]); y = np.asarray(d['y'], float); g = np.asarray(d['groups'])
ug, gi = np.unique(g, return_inverse=True)
def pool_mean(A):
    S = np.zeros((len(ug),) + A.shape[1:]); np.add.at(S, gi, A); n = np.bincount(gi)
    return (S.T / n).T[gi]
def pool_sd(A):
    return np.sqrt(pool_mean((A - pool_mean(A)) ** 2)) + 1e-9
Xc = X - pool_mean(X); Xz = Xc / pool_sd(X)
def centre(p): return p - pool_mean(p)
def within(p, yy, gg): return float(np.mean([spearmanr(p[gg == u], yy[gg == u])[0] for u in np.unique(gg)]))
sets = {'X': X, 'Xc (pool-centred)': Xc, 'Xz (pool z-score)': Xz, 'X + Xc': np.hstack([X, Xc]), 'X + Xz': np.hstack([X, Xz])}
mu, sd = X.mean(0), X.std(0) + 1e-9
for mname in sys.argv[1:] or ['ridge', 'et']:
    print(f'--- {mname}')
    for sname, F in sets.items():
        t0 = time.time(); oof = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(F, y, g):
            if mname == 'ridge':
                m_, s_ = F[tr].mean(0), F[tr].std(0) + 1e-9
                m = Ridge(alpha=10.0).fit((F[tr] - m_) / s_, y[tr]); oof[te] = m.predict((F[te] - m_) / s_)
            else:
                m = ExtraTreesRegressor(n_estimators=200, max_features=0.33, min_samples_leaf=2, n_jobs=3, random_state=0).fit(F[tr], y[tr]); oof[te] = m.predict(F[te])
        print(f'{sname:20s} pooled SROCC {spearmanr(oof, y)[0]:.4f} | after centring predictions in the pool {spearmanr(centre(oof), y)[0]:.4f} | mean within-reference {within(oof, y, g):.4f}   ({time.time()-t0:.0f}s)', flush=True)
