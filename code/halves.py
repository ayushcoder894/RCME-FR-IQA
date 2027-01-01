"""Test F8: the network design on two halves of PIPAL that differ in the level differences between their pools (protocol: results/exp/design_freeze.md, 2027-01-02).

python halves.py rows       the halves 'near' and 'far' of dose.py as row selections -> f8_rows.npz (no rating)
python halves.py score      scores everything once -> f8_tests.json
python halves.py selftest   made-up numbers
The networks (f8-*) come from poolfr.py, started by code/server/run_f8.sh."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_tests as T
import feature_model as F
import pool_effect as P
import dose as D
from final_tests import OUT, SEEDS

ROWS, TESTS = os.path.join(OUT, 'f8_rows.npz'), os.path.join(OUT, 'f8_tests.json')
FORM = {'usual': 'plain', 'within': 'anchored'}
gain = lambda h, a='within', b='usual', s=1: {f'{a}-{h}': s, f'{b}-{h}': -s}
PRIMARY = {'M1': {**gain('far'), **gain('near', s=-1)}, 'M2': gain('far')}
SECOND = {'near: complete design - usual': gain('near'),
          **{f'{h}: anchored - plain, usual loss': gain(h, 'usual anchored') for h in ('near', 'far')},
          **{f'{h}: loss alone, both anchored': gain(h, 'within', 'usual anchored') for h in ('near', 'far')}}


def rows():
    X, names, g = F.table('pipal')
    k = g != F.DROP_TRAIN
    out = {}
    for h, r in D.halves(X[k], names, g[k]).items():
        out[h] = np.zeros(len(g), bool)
        out[h][np.where(k)[0][r]] = True
        print(h, len(np.unique(g[out[h]])), 'pools', out[h].sum(), 'images')
    assert not (out['near'] & out['far']).any()
    np.savez_compressed(ROWS, **out)


def tests(Q, y, g):
    arms = list(Q)
    B = {n: D.boot({a: Q[a][n] for a in arms}, arms, y[n], g[n], [0, i]) for i, n in enumerate(D.NEW)}

    def one(c):
        assert set(c) <= set(arms)
        w = np.array([c.get(a, 0) for a in arms], float)
        d = np.mean([B[n][1] @ w for n in D.NEW], 0)
        return dict(diff=float(np.mean([B[n][0] @ w for n in D.NEW])), ci95=P.ci(d), p=float(min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (T.DRAWS + 1))),
                    per_db={n: dict(diff=float(B[n][0] @ w), ci95=P.ci(B[n][1] @ w)) for n in D.NEW})
    prim = {k: one(c) for k, c in PRIMARY.items()}
    for k, p in zip(prim, T.holm([t['p'] for t in prim.values()])):
        prim[k].update(p_holm=p, confirmed=bool(p < .05 and prim[k]['diff'] > 0))
    return prim, {k: one(c) for k, c in SECOND.items()}, {a: {n: float(B[n][0][i]) for n in D.NEW} for i, a in enumerate(arms)}


def score():
    assert not os.path.exists(TESTS), f'{TESTS} exists: scored once'
    Q = {}
    for l, main in FORM.items():
        for h in ('near', 'far'):
            for n in D.NEW:
                f = [T.forms(f'f8-{l}-{h}-s{s}', n) for s in SEEDS]
                for form in ('plain', 'anchored'):
                    Q.setdefault(f'{l}-{h}' if form == main else f'{l} {form}-{h}', {})[n] = [v[form] for v in f]
    with open(os.path.join(OUT, 'scorings.log'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} halves F8 live,csiq,tid2013 final\n')
    prim, sec, tab = tests(Q, {n: F.ratings(n) for n in D.NEW}, {n: F.table(n)[2] for n in D.NEW})
    json.dump(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), draws=T.DRAWS, seeds=SEEDS, primary=prim, secondary=sec, srocc=tab), open(TESTS, 'w'), indent=1)
    for a, v in tab.items():
        print(f'{a:24s}', ' '.join(f'{n} {x:.4f}' for n, x in v.items()), f'mean {np.mean(list(v.values())):.4f}')
    for k, t in {**prim, **sec}.items():
        print(k, json.dumps(t))
    print('SCORE DONE')


def selftest():
    T.DRAWS = 300
    rng, g = np.random.default_rng(0), {n: np.repeat(np.arange(25), 30) for n in D.NEW}
    y = {n: rng.normal(size=750) for n in D.NEW}
    names = [f'{l}{f}-{h}' for l, f in (('usual', ''), ('usual', ' anchored'), ('within', ''), ('within', ' plain')) for h in ('near', 'far')]
    Q = {a: {n: [y[n] + (1. if a == 'usual-far' else .4) * rng.normal(size=750) for _ in SEEDS] for n in D.NEW} for a in names}
    prim, sec, _ = tests(Q, y, g)
    assert all(t['confirmed'] for t in prim.values()) and len(sec) == 5
    assert sec['far: anchored - plain, usual loss']['diff'] > .05 > abs(sec['near: complete design - usual']['diff'])
    print('SELFTEST PASSED')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) == 2 else ''
    if what not in ('rows', 'score', 'selftest'):
        raise SystemExit(__doc__)
    dict(rows=rows, score=score, selftest=selftest)[what]()
