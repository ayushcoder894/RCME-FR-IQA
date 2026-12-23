"""Exploration. Train on the PIPAL TRAINING set (pool-relative Elo), apply to KADID-10k in pair mode (each pair alone).
KADID-10k is used here as a DEVELOPMENT target for PIPAL-trained models (to be fixed in the design record);
LIVE, CSIQ and TID2013 are not touched. Question: does a regressor fitted only on within-pool differences
(the 'within estimator') give a better absolute scale than the usual pooled fit?"""
import numpy as np, pickle, warnings
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
warnings.filterwarnings('ignore')
P = pickle.load(open('results/features/pipal.pkl', 'rb')); K = pickle.load(open('results/features/kadid10k.pkl', 'rb'))
common = [n for n in P['names'] if n in K['names'] and n != 'dfr_topiq_pipal' and not n.startswith('dfr_topiq')]
print('common features', len(common), '| not in KADID file:', [n for n in P['names'] if n not in K['names']])
Xp = np.nan_to_num(np.asarray(P['X'], float)[:, [list(P['names']).index(n) for n in common]]); yp = np.asarray(P['y'], float); gp = np.asarray(P['groups'])
Xk = np.nan_to_num(np.asarray(K['X'], float)[:, [list(K['names']).index(n) for n in common]]); yk = np.asarray(K['y'], float); gk = np.asarray(K['groups'])
def pm(A, g):
    ug, gi = np.unique(g, return_inverse=True); S = np.zeros((len(ug),) + A.shape[1:]); np.add.at(S, gi, A); return (S.T / np.bincount(gi)).T[gi]
def within(p, y, g): return float(np.mean([spearmanr(p[g == u], y[g == u])[0] for u in np.unique(g)]))
mu, sd = Xp.mean(0), Xp.std(0) + 1e-9
Zp, Zk = (Xp - mu) / sd, (Xk - mu) / sd
Zpc = Zp - pm(Zp, gp); ypc = yp - pm(yp, gp)
refonly = [n for j, n in enumerate(common) if Zpc[:, j].std() < 1e-6]; print('reference-only features (no variation inside a pool):', refonly)
for groups, lab in ((list(range(len(common))), 'all common features'), ([j for j, n in enumerate(common) if n.startswith('pix_')], 'classical metrics only')):
    print(f'--- {lab} ({len(groups)})')
    for a in (1.0, 10.0, 100.0, 1000.0):
        mA = Ridge(alpha=a).fit(Zp[:, groups], yp); mB = Ridge(alpha=a, fit_intercept=False).fit(Zpc[:, groups], ypc)
        pA, pB = mA.predict(Zk[:, groups]), mB.predict(Zk[:, groups])
        print(f'alpha {a:6.0f}: KADID-10k pair mode SROCC  pooled fit {spearmanr(pA, yk)[0]:.4f}  within fit {spearmanr(pB, yk)[0]:.4f} | within-reference: pooled fit {within(pA, yk, gk):.4f}  within fit {within(pB, yk, gk):.4f}')
