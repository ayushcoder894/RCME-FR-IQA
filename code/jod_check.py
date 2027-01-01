"""External check F6: the TID2013 images with ratings that can be compared across references (protocol: results/exp/design_freeze.md, 2027-01-01).

python jod_check.py get        fetches the published file (308,744 bytes, CC BY 4.0) into $IQA_DATA/tid2013_jod and checks its MD5
python jod_check.py run        the check, once -> results/exp/poolfr/f6_jod.json (no rating in it); CPU only
python jod_check.py selftest   made-up numbers
Source: Mikhailiuk, Perez-Ortiz, Mantiuk, Psychometric scaling of TID2013 dataset, QoMEX 2018, DOI 10.17863/CAM.21517."""
import os
import sys
import csv
import json
import time
import hashlib
import zipfile
import urllib.request
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_tests as T
import feature_model as F
import pool_effect as P
from final_tests import OUT, srocc
from feature_model import pool_mean

RES = os.path.join(OUT, 'f6_jod.json')
URL = 'https://api.repository.cam.ac.uk/server/api/core/bitstreams/206ca77f-2b90-47bc-8595-a8c79725f2b5/content'
MD5 = '0c3429f442869a98d5744173691fc15b'
FILE = os.path.join(os.environ.get('IQA_DATA', os.path.join(T.ROOT, 'data')), 'tid2013_jod', 'tid2013_crosscontent_scaled.zip')
TESTED = {'K2': ('f1-public anchored', 'f1-public plain'), 'K3': ('f1-cx-within anchored', 'f1-cx-usual plain'), 'K4': ('trees-full-mundlak', 'trees-full-usual')}
SIGN = {'K1': -1, 'K2': 1, 'K3': 1, 'K4': 1}


def get():
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    for n in range(20):  # the repository is often overloaded (503)
        if os.path.exists(FILE) and hashlib.md5(open(FILE, 'rb').read()).hexdigest() == MD5:
            print('JOD FILE READY')
            return
        try:
            with urllib.request.urlopen(URL, timeout=90) as r, open(FILE + '.part', 'wb') as f:
                f.write(r.read())
            os.replace(FILE + '.part', FILE)
        except Exception as e:
            print('try', n + 1, e, flush=True)
            time.sleep(30)
    raise SystemExit('the file could not be fetched')


def jod():
    """JOD values in the order of the loader."""
    from poolfr import load_db
    assert hashlib.md5(open(FILE, 'rb').read()).hexdigest() == MD5
    with zipfile.ZipFile(FILE) as z:
        rows = list(csv.DictReader(z.read('tid2013_crosscontent_scaled/JOD.csv').decode('utf-8').splitlines()))
    v = {r['Name'].strip().lower(): float(r['JOD']) for r in rows}
    want = [os.path.basename(i['dist']).lower() for i in load_db('tid2013')]
    assert len(rows) == len(v) == 3000 and set(want) == set(v)
    return np.array([v[n] for n in want])


def draws(V, ys, g):
    """SROCC of every predictor with every rating vector per draw of whole references: draws x ratings x predictors. Same draws for all."""
    from scipy.stats import rankdata
    ug = np.unique(g)
    where, A = [np.where(g == u)[0] for u in ug], np.column_stack(V)
    rng, out = np.random.default_rng([0, 0]), np.empty((T.DRAWS, len(ys), A.shape[1]))

    def cor(r):
        Q, R = rankdata(A[r], axis=0), rankdata(np.column_stack(ys)[r], axis=0)
        Q, R = Q - Q.mean(0), R - R.mean(0)
        return (R.T @ Q) / np.sqrt((R * R).sum(0)[:, None] * (Q * Q).sum(0)[None])
    for d in range(T.DRAWS):
        out[d] = cor(np.concatenate([where[j] for j in rng.integers(0, len(ug), len(ug))]))
    return cor(np.arange(len(g))), out


def result(point, d):
    return dict(diff=float(point), ci95=P.ci(d), p=float(min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (T.DRAWS + 1))))


def analyse(S, M, y, j, g):
    """S: {metric: scores}; M: {model: [scores per seed]}; y: original ratings; j: JOD."""
    from scipy.stats import pearsonr, kendalltau
    names, rem = list(S), lambda v: v - pool_mean(v, g)
    need = [a for t in TESTED.values() for a in t]
    V = [S[m] for m in names] + [rem(S[m]) for m in names]
    at = {}
    for a in need:
        at[a] = list(range(len(V), len(V) + len(M[a])))
        V += M[a]
    c, D = draws(V, [y, j], g)
    k = len(names)
    change = lambda C: C[..., k:2 * k] - C[..., :k]
    tests = {'K1': result((change(c)[1] - change(c)[0]).mean(), (change(D)[:, 1] - change(D)[:, 0]).mean(1))}
    for t, (a, b) in TESTED.items():
        tests[t] = dict(a=a, b=b, **result(c[1, at[a]].mean() - c[1, at[b]].mean(), D[:, 1, at[a]].mean(1) - D[:, 1, at[b]].mean(1)))
    for t, p in zip(tests, T.holm([v['p'] for v in tests.values()])):
        tests[t].update(p_holm=p, confirmed=bool(p < .05 and tests[t]['diff'] * SIGN[t] > 0))
    ug, jr = np.unique(g), rem(j)
    lev = lambda v, r: float(pearsonr([v[g == u].mean() for u in ug], [r[g == u].mean() for u in ug])[0])

    def row(vs):
        o = {}
        for s, r in (('original', y), ('jod', j), ('jod, pool means removed', jr)):
            o[s] = dict(pair=float(np.mean([srocc(v, r) for v in vs])), removed=float(np.mean([srocc(rem(v), r) for v in vs])))
            o[s]['change'] = o[s]['removed'] - o[s]['pair']
            if s != 'jod, pool means removed':
                o[s].update(inside=float(np.mean([np.mean([srocc(v[g == u], r[g == u]) for u in ug]) for v in vs])), levels=float(np.mean([lev(v, r) for v in vs])))
        return o
    table = {**{m: row([S[m]]) for m in names}, **{m: row(v) for m, v in M.items()}}
    mean = {s: float(np.mean([table[m][s]['change'] for m in names])) for s in ('original', 'jod', 'jod, pool means removed')}
    scale = dict(share_original=P.share(y, g), share_jod=P.share(j, g), srocc_pooled=srocc(y, j), srocc_inside=float(np.mean([srocc(y[g == u], j[g == u]) for u in ug])),
                 srocc_pool_means_of_jod_removed=srocc(y, jr))
    order = {s: float(kendalltau([table[m]['original']['pair'] for m in names], [table[m]['jod'][s] for m in names])[0]) for s in ('pair', 'removed')}
    ci = {s: P.ci(change(D)[:, i].mean(1)) for i, s in enumerate(('original', 'jod'))}
    return dict(tests=tests, scale=scale, mean_change=mean, mean_change_ci95=ci, order_of_metrics_original_pair_against_jod=order, table=table)


def run():
    assert not os.path.exists(RES), f'{RES} exists: run once'
    S, g = P.metric_scores('tid2013', P.METRICS)
    R, _ = P.metric_scores('tid2013', P.RATED)
    M = {**{m: [v] for m, v in R.items()}, **P.model_scores('tid2013')}
    assert set(S) == set(P.METRICS)
    j, y = jod(), F.ratings('tid2013')
    with open(os.path.join(OUT, 'scorings.log'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} jod_check F6 tid2013 (original and JOD) final\n')
    res = analyse(S, M, y, j, g)
    json.dump(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), draws=T.DRAWS, **res), open(RES, 'w'), indent=1)
    for k in ('scale', 'mean_change', 'mean_change_ci95', 'order_of_metrics_original_pair_against_jod'):
        print(k, json.dumps(res[k]))
    for m, o in res['table'].items():
        print(f'{m:32s}' + ' | '.join(f'{s}: pair {v["pair"]:.4f} removed {v["removed"]:.4f} ({v["change"]:+.4f})' + (f' inside {v["inside"]:.4f} levels {v["levels"]:+.3f}' if 'inside' in v else '')
                                      for s, v in o.items()))
    for k, t in res['tests'].items():
        print(k, json.dumps(t))
    print('RUN DONE')


def selftest():
    T.DRAWS = 300
    rng, g = np.random.default_rng(0), np.repeat(np.arange(25), 40)
    q, level, content = rng.normal(size=1000), .6 * rng.normal(size=25)[g], .8 * rng.normal(size=25)[g]
    j, y = q + level, q - pool_mean(q, g)
    S = {f'm{k}': q + level + .5 * rng.normal(size=1000) for k in range(5)}  # these know the true levels: removal helps on y and costs on j
    good, bad = [q + level + .3 * rng.normal(size=1000) for _ in range(3)], [q + content + .3 * rng.normal(size=1000) for _ in range(3)]
    r = analyse(S, {a: (good if k == 0 else bad) for t in TESTED.values() for k, a in enumerate(t)}, y, j, g)
    assert all(t['confirmed'] for t in r['tests'].values()), r['tests']
    assert r['mean_change']['original'] > 0 > r['mean_change']['jod'] and r['scale']['share_original'] < 1e-9
    assert abs(r['mean_change']['original'] - r['mean_change']['jod, pool means removed']) < 1e-9
    print('SELFTEST PASSED')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) == 2 else ''
    if what not in ('get', 'run', 'selftest'):
        raise SystemExit(__doc__)
    dict(get=get, run=run, selftest=selftest)[what]()
