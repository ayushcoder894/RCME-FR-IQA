"""Test F11: the network design against two known ways to train on ratings without pool levels (protocol: results/exp/design_freeze.md, 2027-01-02).

python alternatives.py score      scores everything once -> f11_tests.json
python alternatives.py selftest   losses and bookkeeping on made-up numbers
rank: fidelity loss on pairs of versions of the same reference (UNIQUE, A-FINE). offset: usual loss with one free offset per training pool
(fixed effects). The networks (f11-*) come from poolfr.py, started by code/server/run_f11.sh; usual and complete design are those of F1."""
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
from final_tests import OUT, SEEDS, srocc

TESTS = os.path.join(OUT, 'f11_tests.json')
MAIN, ALL = ('live', 'csiq'), ('live', 'csiq', 'tid2013', 'kadid10k')
NAMES = {'tq': 'TOPIQ', 'cx': 'ConvNeXt'}
TAGS = [f'f1-{b}-{l}' for b in NAMES for l in ('usual', 'within')] + [f'f11-{b}-{l}' for b in NAMES for l in ('rank', 'offset')]
PRIMARY = {}
for _l, _k in (('rank', 1), ('offset', 3)):
    for _n, _b in enumerate(NAMES):
        PRIMARY[f'S{_k + _n}'] = (f'f11-{_b}-{_l} anchored', f'f11-{_b}-{_l} plain')
        PRIMARY[f'S{_k + _n + 4}'] = (f'f1-{_b}-within anchored', f'f11-{_b}-{_l} plain')
PRIMARY = dict(sorted(PRIMARY.items()))
SECOND = {f'{NAMES[b]}: complete design - {l} anchored': (f'f1-{b}-within anchored', f'f11-{b}-{l} anchored') for b in NAMES for l in ('rank', 'offset')}
SECOND.update({f'{NAMES[b]}: {l} plain - usual plain': (f'f11-{b}-{l} plain', f'f1-{b}-usual plain') for b in NAMES for l in ('rank', 'offset')})


def tests(Q, y, g):
    arms = list(Q)
    B = {n: D.boot({a: Q[a][n] for a in arms}, arms, y[n], g[n], [0, i]) for i, n in enumerate(ALL)}

    def one(pair, dbs):
        i, j = (arms.index(a) for a in pair)
        d = np.mean([B[n][1][:, i] - B[n][1][:, j] for n in dbs], 0)
        per = {n: dict(diff=float(B[n][0][i] - B[n][0][j]), ci95=P.ci(B[n][1][:, i] - B[n][1][:, j])) for n in dbs}
        return dict(a=pair[0], b=pair[1], diff=float(np.mean([v['diff'] for v in per.values()])), ci95=P.ci(d),
                    p=float(min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (T.DRAWS + 1))), per_db=per)
    prim = {k: one(c, MAIN) for k, c in PRIMARY.items()}
    for k, p in zip(prim, T.holm([t['p'] for t in prim.values()])):
        prim[k].update(p_holm=p, passed=bool(p < .05 and prim[k]['diff'] > 0 and min(v['diff'] for v in prim[k]['per_db'].values()) >= -.005))
    sec = {f'{k}, LIVE and CSIQ': one(c, MAIN) for k, c in SECOND.items()}
    sec.update({f'{k}, TID2013 and KADID-10k': one(c, ALL[2:]) for k, c in {**PRIMARY, **SECOND}.items()})
    return prim, sec, {a: {n: float(B[n][0][i]) for n in ALL} for i, a in enumerate(arms)}


def score():
    assert not os.path.exists(TESTS), f'{TESTS} exists: scored once'
    Q = {}
    for a in TAGS:
        for n in ALL:
            f = [T.forms(f'{a}-s{s}', n) for s in SEEDS]
            for form in ('plain', 'anchored'):
                Q.setdefault(f'{a} {form}', {})[n] = [v[form] for v in f]
    with open(os.path.join(OUT, 'scorings.log'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} alternatives F11 live,csiq,tid2013,kadid10k final\n')
    prim, sec, tab = tests(Q, {n: F.ratings(n) for n in ALL}, {n: F.table(n)[2] for n in ALL})
    json.dump(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), draws=T.DRAWS, seeds=SEEDS, primary=prim, secondary=sec, srocc=tab), open(TESTS, 'w'), indent=1)
    for a, v in tab.items():
        print(f'{a:26s}', ' '.join(f'{n} {x:.4f}' for n, x in v.items()))
    for k, t in {**prim, **sec}.items():
        print(k, json.dumps(t))
    print('SCORE DONE')


def selftest():
    import torch
    from poolfr import rank_loss
    t = torch.randn(3, 4)
    shift = torch.randn(3, 1)
    good, bad = rank_loss((5 * t + shift).flatten(), t.flatten(), 3, 4), rank_loss((-5 * t).flatten(), t.flatten(), 3, 4)
    assert good < .2 < bad and abs(good - rank_loss((5 * t).flatten(), t.flatten(), 3, 4)) < 1e-5  # the level of a pool does not matter
    assert abs(rank_loss(torch.zeros(12), torch.zeros(12), 3, 4)) < 1e-4
    T.DRAWS = 1000  # the smallest p is 2 / 1001, times 8 below .05
    rng, g = np.random.default_rng(0), {n: np.repeat(np.arange(25), 30) for n in ALL}
    y = {n: rng.normal(size=750) for n in ALL}
    Q = {f'{a} {f}': {n: [y[n] + (.9 if f == 'plain' else .4) * rng.normal(size=750) for _ in SEEDS] for n in ALL} for a in TAGS for f in ('plain', 'anchored')}
    prim, sec, tab = tests(Q, y, g)
    assert list(prim) == [f'S{k}' for k in range(1, 9)] and all(v['passed'] for v in prim.values()) and len(sec) == 24
    a = prim['S1']['a']
    assert abs(tab[a]['live'] - np.mean([srocc(v, y['live']) for v in Q[a]['live']])) < 1e-12
    print('SELFTEST PASSED')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) == 2 else ''
    if what not in ('score', 'selftest'):
        raise SystemExit(__doc__)
    dict(score=score, selftest=selftest)[what]()
