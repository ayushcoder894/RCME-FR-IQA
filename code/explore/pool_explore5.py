"""Exploration on INNER folds only (training references of each outer split; test references never used).
Do pool-relative copies of the features help a trained regressor? ExtraTrees stands in for the in-context head (CPU)."""
import numpy as np, os, sys, warnings, time
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
warnings.filterwarnings('ignore'); sys.path.insert(0, 'code'); os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import run_exp
def pm(A, g):
    ug, gi = np.unique(g, return_inverse=True); S = np.zeros((len(ug),) + A.shape[1:]); np.add.at(S, gi, A); return (S.T / np.bincount(gi)).T[gi]
for db, ns in (('tid2013', 10), ('csiq', 10), ('live', 10), ('kadid10k', 2)):
    d = run_exp.load(db); X = np.nan_to_num(np.asarray(d['X'], float)); y = np.asarray(d['y'], float); g = np.asarray(d['groups'])
    Xc = X - pm(X, g); Xz = Xc / (np.sqrt(pm(Xc ** 2, g)) + 1e-9)       # pools = all distorted images of a reference; no ratings used
    sets = {'X': X, 'Xz': Xz, 'X+Xz': np.hstack([X, Xz])}
    res = {k: [] for k in sets}; resc = {k: [] for k in sets}; t0 = time.time()
    for s, (tr, te) in enumerate(run_exp.splits(d, 10)[:ns]):
        for k, F in sets.items():
            oof = np.zeros(len(tr))
            for a, b in GroupKFold(5).split(tr, groups=g[tr]):
                oof[b] = ExtraTreesRegressor(n_estimators=200, max_features=0.33, min_samples_leaf=2, n_jobs=3, random_state=s).fit(F[tr[a]], y[tr[a]]).predict(F[tr[b]])
            res[k].append(spearmanr(oof, y[tr])[0]); resc[k].append(spearmanr(oof - pm(oof, g[tr]), y[tr])[0])
    base = np.array(res['X'])
    print(f'{db:9s} ({ns} splits, {time.time()-t0:.0f}s): ' + ' | '.join(f'{k} {np.mean(res[k]):.4f} (centred pred. {np.mean(resc[k]):.4f}; wins vs X {int((np.array(res[k]) > base).sum())}/{ns})' for k in sets), flush=True)
