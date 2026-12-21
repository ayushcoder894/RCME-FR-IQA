"""Where is the remaining error on the small databases?  python residuals.py [db1,db2,...]   (default live,csiq)

Uses only out-of-fold predictions on the training references of the ten splits (no test prediction) and runs from the files in results/.
Final model: out-of-fold predictions of all heads, combined with the saved weights of each split. Every split is mapped to the score scale
by a cubic polynomial fitted on its training rows; the residuals of an image are averaged over the splits in which it was a training image.
Printed and saved (results/exp/residuals.json):
 share of residual variance explained by the mean residual of each distortion type / of each reference, as R^2 and as adjusted R^2
 (corrected for the number of groups), and the correlation of the mean residuals per reference between two unrelated models: the average of the
 17 tabular heads and TOPIQ-FR trained on KADID-10k only (cross_net.py net)."""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_exp import splits, OUT
from make_tables import labels


def z(v, ref=None):
    ref = v if ref is None else ref
    return (v - ref.mean(0)) / ref.std(0)


def share(r, q):
    """R^2 and adjusted R^2 of the group means."""
    u, k = np.unique(q, return_inverse=True)
    mu = np.bincount(k, r) / np.bincount(k)
    r2 = 1 - ((r - mu[k]) ** 2).sum() / ((r - r.mean()) ** 2).sum()
    return float(r2), float(1 - (1 - r2) * (len(r) - 1) / (len(r) - len(u)))


if __name__ == '__main__':
    res = {}
    for db in (sys.argv[1] if len(sys.argv) > 1 else 'live,csiq').split(','):
        d = labels(db)
        y, g, t = d['y'], d['groups'], d['dtype']
        final = json.load(open(os.path.join(OUT, f'intranet_{db}.json')))
        topiq = np.load(os.path.join(OUT, 'cross_heads', 'net-e6-c320-f2.npz'))[db]
        P = {k: np.full((10, len(y)), np.nan) for k in ('final', '17 heads', 'TOPIQ-FR')}
        for s, (tr, _) in enumerate(splits(d, 10)):
            q = np.load(os.path.join(OUT, 'preds', f'intra_{db}_s{s}.npz'))
            assert np.allclose(q['ytr'], y[tr])
            oof = np.column_stack([q['oof']] + [np.load(os.path.join(OUT, 'preds_net', f'{db}_{n}_s{s}.npz'))['oof'] for n in final['nets']])
            w = np.array(list(final['splits'][s]['weights'].values()))
            for k, v in (('final', z(oof) @ w), ('17 heads', z(q['oof']).mean(1)), ('TOPIQ-FR', topiq[tr])):
                P[k][s, tr] = np.polyval(np.polyfit(v, y[tr], 3), v)
        R = {k: y - np.nanmean(v, 0) for k, v in P.items()}
        assert all(np.isfinite(r).all() for r in R.values()), 'an image was never a training image'
        O = {k: np.array([r[g == u].mean() for u in np.unique(g)]) for k, r in R.items()}
        res[db] = dict(residual_sd=float(R['final'].std() / y.std()), type=share(R['final'], t), reference=share(R['final'], g),
                       offset_corr=float(np.corrcoef(O['17 heads'], O['TOPIQ-FR'])[0, 1]),
                       residual_corr=float(np.corrcoef(R['17 heads'], R['TOPIQ-FR'])[0, 1]), n_refs=len(np.unique(g)))
        print(db, json.dumps(res[db]), flush=True)
    json.dump(res, open(os.path.join(OUT, 'residuals.json'), 'w'), indent=1)
