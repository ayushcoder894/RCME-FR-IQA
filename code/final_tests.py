"""Scoring of the final tests F1 and F2 (protocol: results/exp/design_freeze.md, 2027-01-01).

python final_tests.py            scores everything once; refuses while a run or a prediction is missing
python final_tests.py selftest   checks of the arithmetic on random numbers, no rating is read

Output: results/exp/poolfr/final_tests.json (correlations and tests only, no rating)."""
import os
import sys
import json
import time
import numpy as np
from scipy.stats import rankdata, spearmanr, pearsonr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get('RCME_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'exp', 'poolfr')
SEEDS, DRAWS, PRIMARY = (1, 2, 3), 5000, ('live', 'csiq')
ARMS = {'f1-tq-usual': 'plain', 'f1-tq-within': 'anchored', 'f1-cx-usual': 'plain', 'f1-cx-within': 'anchored', 'f2-split': 'anchored',
        'f2-usual': 'plain', 'f2-usualp': 'plain', 'f2-kadid': 'plain'}  # the form of the score that the protocol prescribes
TESTS = {'H1': ('f1-tq-within', 'anchored', 'f1-tq-usual', 'plain'), 'H2': ('f1-cx-within', 'anchored', 'f1-cx-usual', 'plain'),
         'H3': ('f1-public', 'anchored', 'f1-public', 'plain'), 'H4': ('f2-split', 'anchored', 'f2-usual', 'plain')}
SECOND = {'F1 TOPIQ, loss alone (both anchored)': ('f1-tq-within', 'anchored', 'f1-tq-usual', 'anchored'),
          'F1 ConvNeXt, loss alone (both anchored)': ('f1-cx-within', 'anchored', 'f1-cx-usual', 'anchored'),
          'F2 loss alone (both anchored)': ('f2-split', 'anchored', 'f2-usual', 'anchored'),
          'F2 split against KADID-10k alone': ('f2-split', 'anchored', 'f2-kadid', 'plain'),
          'F2 split against usual on the same batches': ('f2-split', 'anchored', 'f2-usualp', 'plain')}
SHARED_PUBLIC = {'csiq': ('aerial_city',), 'kadid10k': ('I38', 'I71')}  # photographs in the training data of the public weights


def tags(arm):
    return [arm] if arm == 'f1-public' else [f'{arm}-s{s}' for s in SEEDS]


def dbs(arm):
    return ('live', 'csiq', 'tid2013') + (('kadid10k',) if arm.startswith('f1') else ())


def srocc(a, b):
    a, b = rankdata(a), rankdata(b)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def forms(tag, name):
    cfg = json.load(open(os.path.join(OUT, tag + '.json')))
    with np.load(os.path.join(OUT, tag + '.npz')) as z:
        assert str(z['run']) == cfg['run'], f'{tag}: scores and settings of different runs'
        q, rr = z[f'q_{name}'], z[f'rr_{name}']
    assert np.isfinite(q).all() and np.isfinite(rr).all(), f'{tag} {name}: scores missing or not finite'
    return dict(plain=q + rr, anchored=q) if cfg['anchor'] else dict(plain=q, anchored=q - rr)


def boot(a, b, y, g, rng):
    """Difference in SROCC (a minus b, mean over the runs) per draw of whole references. a, b: lists of score vectors."""
    ug = np.unique(g)
    where = [np.where(g == u)[0] for u in ug]
    out = np.empty(DRAWS)
    for k in range(DRAWS):
        r = np.concatenate([where[j] for j in rng.integers(0, len(ug), len(ug))])
        out[k] = np.mean([srocc(v[r], y[r]) for v in a]) - np.mean([srocc(v[r], y[r]) for v in b])
    return out


def compare(a, b, y, g, names=PRIMARY):
    """a, b: {database: list of score vectors}."""
    per = {n: float(np.mean([srocc(v, y[n]) for v in a[n]]) - np.mean([srocc(v, y[n]) for v in b[n]])) for n in names}
    draws = {n: boot(a[n], b[n], y[n], g[n], np.random.default_rng([0, i])) for i, n in enumerate(names)}
    d = np.mean([draws[n] for n in names], 0)
    p = min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (DRAWS + 1))
    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return dict(diff=float(np.mean(list(per.values()))), ci95=ci(d), p=float(p), per_db={n: dict(diff=per[n], ci95=ci(draws[n])) for n in names})


def holm(ps):
    order, out, top = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        top = max(top, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = top
    return out.tolist()


def selftest():
    global DRAWS
    DRAWS = 300
    rng = np.random.default_rng(1)
    g = {n: np.repeat(np.arange(30), 25) for n in PRIMARY}
    y = {n: rng.normal(size=750) for n in PRIMARY}
    good, bad = [{n: [y[n] + s * rng.normal(size=750) for _ in SEEDS] for n in PRIMARY} for s in (.3, .6)]
    r1, r2, r3 = compare(good, bad, y, g), compare(bad, good, y, g), compare(good, good, y, g)
    print('better arm:', r1, '\nthe other way round:', r2, '\nthe same arm twice:', r3)
    v = np.round(rng.normal(size=200), 1)
    w = v + rng.normal(size=200)
    assert abs(srocc(v, w) - spearmanr(v, w)[0]) < 1e-12
    assert r1['diff'] > 0 and r1['p'] < .02 and abs(r1['diff'] + r2['diff']) < 1e-12 and r3['diff'] == 0 and r3['p'] == 1
    assert np.allclose(holm([.01, .04, .03, .5]), [.04, .09, .09, .5])
    print('SELFTEST PASSED')


def main():
    from poolfr import load_db, judge
    from run_exp import metrics
    path = os.path.join(OUT, 'final_tests.json')
    assert not os.path.exists(path), f'{path} exists: the final tests are scored once'
    arms = list(ARMS) + ['f1-public']
    S = {a: {n: [forms(t, n) for t in tags(a)] for n in dbs(a)} for a in arms}  # fails here if anything is missing; no rating has been read
    with open(os.path.join(OUT, 'scorings.log'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} final_tests F1+F2 live,csiq,tid2013,kadid10k final\n')
    y, g = {}, {}
    for n in ('live', 'csiq', 'tid2013', 'kadid10k'):
        its = load_db(n)
        y[n], g[n] = np.array([i['score'] for i in its], float), np.array([i['ref_id'] for i in its])
    table = {}
    for a in arms:
        for n in dbs(a):
            ug = np.unique(g[n])
            assert all(len(f['plain']) == len(y[n]) for f in S[a][n])
            for form in ('plain', 'anchored'):
                rows = []
                for f in S[a][n]:
                    q = f[form]
                    qm, ym = [np.array([v[g[n] == u].mean() for u in ug]) for v in (q, y[n])]
                    r = dict(pair=metrics(q, y[n], mapped=True), inside=float(np.mean([srocc(q[g[n] == u], y[n][g[n] == u]) for u in ug])),
                             levels=float(pearsonr(qm, ym)[0]))
                    if n == 'tid2013':
                        r['pool'] = metrics(judge(q, g[n], 'pool'), y[n], mapped=True)
                    if a == 'f1-public' and n in SHARED_PUBLIC:
                        m = ~np.isin(g[n], SHARED_PUBLIC[n])
                        assert len(set(g[n][~m])) == len(SHARED_PUBLIC[n]), 'the shared references were not found'
                        r['pair_without_shared'] = metrics(q[m], y[n][m], mapped=True)
                    rows.append(r)
                sr = [r['pair']['srocc'] for r in rows]
                table[f'{a} {n} {form}'] = dict(prescribed=ARMS.get(a) == form, srocc_mean=float(np.mean(sr)), srocc_seeds=sr, runs=rows)
    pick = lambda a, form: {n: [f[form] for f in S[a][n]] for n in PRIMARY}
    run = lambda T: {k: dict(a=f'{t[0]} {t[1]}', b=f'{t[2]} {t[3]}', **compare(pick(*t[:2]), pick(*t[2:]), y, g)) for k, t in T.items()}
    tests = run(TESTS)
    for k, p in zip(tests, holm([t['p'] for t in tests.values()])):
        t = tests[k]
        t['p_holm'] = p
        t['passed'] = bool(t['diff'] > 0 and p < .05 and min(v['diff'] for v in t['per_db'].values()) >= -.005)
    res = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), draws=DRAWS, seeds=SEEDS, primary=tests, secondary=run(SECOND), table=table)
    json.dump(res, open(path, 'w'), indent=1)
    for k, v in table.items():
        pool = f'  pool {np.mean([r["pool"]["srocc"] for r in v["runs"]]):.4f}' if 'pool' in v['runs'][0] else ''
        print(f'{"*" if v["prescribed"] else " "} {k:38s} SROCC {v["srocc_mean"]:.4f} {np.round(v["srocc_seeds"], 4).tolist()}'
              f'  PLCC {np.mean([r["pair"]["plcc"] for r in v["runs"]]):.4f}{pool}')
    for k, t in {**tests, **res['secondary']}.items():
        print(k, json.dumps(t))


if __name__ == '__main__':
    selftest() if sys.argv[1:] == ['selftest'] else main()
