"""Exploration 6 (development data only). Two questions.
(1) Label statistics on the training references of split 0: is the spread of the ratings inside a pool also constant?
(2) PIPAL training set -> KADID-10k in pair mode (KADID-10k = development target for PIPAL-trained models):
    can a non-linear regressor be fitted 'within pools' and still score a single pair? Tested forms:
    usual     : features x, rating y
    mundlak   : features [x, pool mean of x], rating y; pair mode = the pool mean is replaced by the average pool of the training set
    zwithin   : features (x - pool mean) / pool SD, rating y - pool mean of y; pair mode = (x - average pool mean) / average pool SD
    Features trained on KADID-10k ratings (TOPIQ-FR, DISTS) are left out."""
import sys, pickle, warnings
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
warnings.filterwarnings('ignore')
sys.path.insert(0, 'code')


def pm(A, g, fn=np.mean):
    out = np.zeros_like(A, dtype=float)
    for u in np.unique(g):
        m = g == u
        out[m] = fn(A[m], axis=0)
    return out


def within(p, y, g):
    return float(np.mean([spearmanr(p[g == u], y[g == u])[0] for u in np.unique(g)]))


if 'labels' in sys.argv:
    from run_exp import load, splits
    for db in ('tid2013', 'kadid10k', 'live', 'csiq', 'vclfer'):
        d = load(db); tr = splits(d, 10)[0][0]
        y, g = np.asarray(d['y'], float)[tr], np.asarray(d['groups'])[tr]
        m = np.array([y[g == u].mean() for u in np.unique(g)]); s = np.array([y[g == u].std() for u in np.unique(g)])
        print(f'{db:9s} refs {len(m):3d}  SD(pool means)/SD(all) {m.std() / y.std():.3f}   pool SD: mean {s.mean():.3f} of total SD {y.std():.3f} (ratio {s.mean() / y.std():.3f}), CV of pool SD {s.std() / s.mean():.3f}')
    P = pickle.load(open('results/features/pipal.pkl', 'rb')); y, g = np.asarray(P['y'], float), np.asarray(P['groups'])
    m = np.array([y[g == u].mean() for u in np.unique(g)]); s = np.array([y[g == u].std() for u in np.unique(g)])
    print(f'pipal-trn refs {len(m):3d}  SD(pool means)/SD(all) {m.std() / y.std():.3f}   pool SD: mean {s.mean():.1f} of total SD {y.std():.1f} (ratio {s.mean() / y.std():.3f}), CV of pool SD {s.std() / s.mean():.3f}')
    sys.exit()

P = pickle.load(open('results/features/pipal.pkl', 'rb')); K = pickle.load(open('results/features/kadid10k.pkl', 'rb'))
common = [n for n in P['names'] if n in K['names'] and not n.startswith('dfr_topiq') and 'dists' not in n]
print('features', len(common), '| left out:', [n for n in P['names'] if n in K['names'] and n not in common])
Xp = np.nan_to_num(np.asarray(P['X'], float)[:, [list(P['names']).index(n) for n in common]]); yp = np.asarray(P['y'], float); gp = np.asarray(P['groups'])
Xk = np.nan_to_num(np.asarray(K['X'], float)[:, [list(K['names']).index(n) for n in common]]); yk = np.asarray(K['y'], float); gk = np.asarray(K['groups'])
mu, sd = Xp.mean(0), Xp.std(0) + 1e-9
Zp, Zk = (Xp - mu) / sd, (Xk - mu) / sd
Mp, Sp = pm(Zp, gp), pm(Zp, gp, np.std) + 1e-6
Mk, Sk = pm(Zk, gk), pm(Zk, gk, np.std) + 1e-6
m0, s0 = Mp.mean(0), Sp.mean(0)  # the average pool of the training set
ypc = yp - pm(yp[:, None], gp)[:, 0]
sets = {'all': list(range(len(common))), 'classical': [j for j, n in enumerate(common) if n.startswith('pix_')]}
which = sys.argv[1] if len(sys.argv) > 1 else 'ridge'
for lab, c in sets.items():
    def mk():
        return Ridge(alpha=100.0) if which == 'ridge' else ExtraTreesRegressor(300, min_samples_leaf=3, max_features=0.33, n_jobs=4, random_state=0)
    rows = []
    f = mk().fit(Zp[:, c], yp); p = f.predict(Zk[:, c]); rows.append(('usual', p))
    f = mk().fit(np.hstack([Zp[:, c], Mp[:, c]]), yp)
    rows.append(('mundlak, pair mode (average pool)', f.predict(np.hstack([Zk[:, c], np.tile(m0[c], (len(Zk), 1))]))))
    rows.append(('mundlak, pool mode (own pool)', f.predict(np.hstack([Zk[:, c], Mk[:, c]]))))
    f = mk().fit(((Zp - Mp) / Sp)[:, c], ypc)
    rows.append(('zwithin, pair mode (average pool)', f.predict(((Zk - m0) / s0)[:, c])))
    rows.append(('zwithin, pool mode (own pool)', f.predict(((Zk - Mk) / Sk)[:, c])))
    f = mk().fit((Zp - Mp)[:, c], ypc)
    rows.append(('centred fit, pair mode (average pool)', f.predict((Zk - m0)[:, c])))
    print(f'--- {which}, {lab} ({len(c)} features): KADID-10k SROCC pooled | mean within-reference')
    for n, p in rows:
        print(f'  {n:40s} {spearmanr(p, yk)[0]:.4f} | {within(p, yk, gk):.4f}', flush=True)
