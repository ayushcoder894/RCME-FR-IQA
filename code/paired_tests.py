"""Paired tests between models scored on the same ten KADID-10k splits: python paired_tests.py

Compares the frozen-feature model, the ConvNeXt-T network trained on each split, the model that fuses both and, once all ten splits are
done, the same-split baseline TOPIQ-FR fine-tuned on each split (net_head.py kadid10k all pipal 6 320 --freeze=2 --test-only). For every pair it reports
the mean per-split difference in SROCC and PLCC, the number of splits won, the corrected resampled t-test of Nadeau and Bengio (2003),
which widens the variance by n_test/n_train because the training sets of the splits overlap, and the exact two-sided Wilcoxon signed-rank
test (smallest possible p with ten splits: 0.002). Output: results/exp/paired_tests.json"""
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_exp import load, splits, metrics, OUT


def corrected_t(d, ratio):
    """Nadeau-Bengio corrected resampled t-test; ratio = n_test / n_train."""
    d = np.asarray(d, float)
    j = len(d)
    t = d.mean() / np.sqrt((1 / j + ratio) * d.var(ddof=1))
    return float(t), float(2 * stats.t.sf(abs(t), j - 1))


def compare(a, b, ratio):
    out = {}
    for m in ('srocc', 'plcc'):
        d = np.array([x[m] - y[m] for x, y in zip(a, b)])
        t, p = corrected_t(d, ratio)
        out[m] = dict(mean_diff=float(d.mean()), min_diff=float(d.min()), max_diff=float(d.max()), wins=int((d > 0).sum()),
                      corrected_t=t, corrected_t_p=p, wilcoxon_p=float(stats.wilcoxon(d, alternative='two-sided', method='exact').pvalue))
    return out


if __name__ == '__main__':
    db = 'kadid10k'
    d = load(db)
    y = d['y'].astype(np.float64)
    S = list(splits(d, 10))
    ratio = float(np.mean([len(te) / len(tr) for tr, te in S]))
    rows = {'fused': [dict(srocc=s['srocc'], plcc=s['plcc']) for s in json.load(open(os.path.join(OUT, f'intranet_fs_{db}.json')))['splits']],
            'frozen': [dict(srocc=s['srocc'], plcc=s['plcc']) for s in json.load(open(os.path.join(OUT, f'intranet_{db}.json')))['splits']],
            'network': []}
    for s, (tr, te) in enumerate(S):
        z = np.load(os.path.join(OUT, 'preds_net', f'{db}_fs-cnxt-e6-c320_s{s}.npz'))
        assert (z['te'] == te).all() and np.isfinite(z['pte']).all()
        rows['network'].append(metrics(z['pte'], y[te], mapped=True))
    tp = [os.path.join(OUT, 'preds_net', f'{db}_topiq2-pipal-e6-c320-f2_s{s}.npz') for s in range(len(S))]
    if all(os.path.exists(f) and np.isfinite(np.load(f)['pte']).all() for f in tp):
        rows['topiq'] = []
        for (tr, te), f in zip(S, tp):
            z = np.load(f)
            assert (z['te'] == te).all()
            rows['topiq'].append(metrics(z['pte'], y[te], mapped=True))
    pairs = [('fused', 'network'), ('fused', 'frozen'), ('network', 'frozen')]
    if 'topiq' in rows:
        pairs += [('frozen', 'topiq'), ('fused', 'topiq'), ('network', 'topiq')]
    res = dict(db=db, n_splits=len(S), test_train_ratio=ratio,
               mean={k: {m: float(np.mean([x[m] for x in v])) for m in ('srocc', 'plcc')} for k, v in rows.items()},
               std={k: {m: float(np.std([x[m] for x in v])) for m in ('srocc', 'plcc')} for k, v in rows.items()},
               per_split={k: v for k, v in rows.items()},
               pairs={f'{a} - {b}': compare(rows[a], rows[b], ratio) for a, b in pairs})
    json.dump(res, open(os.path.join(OUT, 'paired_tests.json'), 'w'), indent=1)
    print(f'test/train ratio {ratio:.3f}; means', {k: (round(v["srocc"], 4), round(v["plcc"], 4)) for k, v in res['mean'].items()})
    for k, v in res['pairs'].items():
        for m, r in v.items():
            print(f'{k:18s} {m}: diff {r["mean_diff"]:+.4f} [{r["min_diff"]:+.4f}, {r["max_diff"]:+.4f}] wins {r["wins"]}/10 '
                  f'corrected t p={r["corrected_t_p"]:.4f} Wilcoxon p={r["wilcoxon_p"]:.4f}')
