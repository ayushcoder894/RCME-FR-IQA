"""Controlled experiment F7: when do pool-relative ratings in the training data harm a model? (protocol: results/exp/design_freeze.md, 2027-01-01)

python dose.py rows       selections of KADID-10k training images -> f7_rows.npz (levels of the distortions only, no rating)
python dose.py features   (CPU) trees on the selections and on halves of PIPAL -> f7_features.npz; no rating of a target is read
python dose.py score      scores everything once -> f7_tests.json
python dose.py selftest   made-up numbers
The networks (f7-*) come from poolfr.py with --rows and --level, started by code/server/run_f7.sh.

Selections: 50 of the 125 versions of each of the 81 references. Dose d: reference r has a tilt t between -1 and 1, evenly spaced and given out
at random; the number of images with distortion level l (1 to 5) is proportional to exp(d t (l - 3)), at most 25; d = 0: ten of each level.
So the pools have the same size and, with d > 0, different mean quality. rel: the mean rating of every selected pool is removed. abs: kept."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_tests as T
import feature_model as F
import pool_effect as P
from final_tests import OUT, SEEDS, srocc

ROWS, FEATS, TESTS = (os.path.join(OUT, f) for f in ('f7_rows.npz', 'f7_features.npz', 'f7_tests.json'))
DOSES = {'d0': 0.0, 'd5': 0.5, 'd10': 1.0}
NEW = ('live', 'csiq', 'tid2013')
SIZE, CAP = 50, 25
NETS = {'usual-rel-d0': 'plain', 'usual-rel-d10': 'plain', 'usual-abs-d0': 'plain', 'usual-abs-d10': 'plain', 'within-rel-d0': 'anchored', 'within-rel-d10': 'anchored'}
# sums of arms with signs; every arm is the mean over three random states
PRIMARY = {
    'L1': {'trees-full-mundlak-rel-d10': 1, 'trees-full-usual-rel-d10': -1, 'trees-full-mundlak-rel-d0': -1, 'trees-full-usual-rel-d0': 1},
    'L2': {'net-within-rel-d10': 1, 'net-usual-rel-d10': -1, 'net-within-rel-d0': -1, 'net-usual-rel-d0': 1},
    'L3': {'trees-full-usual-abs-d10': 1, 'trees-full-usual-rel-d10': -1, 'trees-full-usual-abs-d0': -1, 'trees-full-usual-rel-d0': 1},
    'L4': {'net-usual-abs-d10': 1, 'net-usual-rel-d10': -1, 'net-usual-abs-d0': -1, 'net-usual-rel-d0': 1},
    'L5': {'trees-full-mundlak-pipal-far': 1, 'trees-full-usual-pipal-far': -1, 'trees-full-mundlak-pipal-near': -1, 'trees-full-usual-pipal-near': 1}}


def quota(w):
    q, free = np.zeros(5), np.ones(5, bool)
    while True:
        q[free] = (SIZE - q[~free].sum()) * w[free] / w[free].sum()
        over = free & (q > CAP)
        if not over.any():
            break
        q[over] = CAP
        free &= ~over
    f = np.floor(q + 1e-9).astype(int)
    for i in np.argsort(-(q - f), kind='stable')[:SIZE - f.sum()]:
        f[i] += 1
    assert f.sum() == SIZE and f.max() <= CAP
    return f


def rows():
    from poolfr import load_db
    its = load_db('kadid10k')
    lev = np.array([int(os.path.splitext(os.path.basename(i['dist']))[0].split('_')[2]) for i in its])
    g, out = np.array([i['ref_id'] for i in its]), {}
    ug = np.unique(g)
    assert len(ug) == 81 and all((lev[g == u] == l).sum() == 25 for u in ug for l in range(1, 6))
    X, names, h = F.table('kadid10k')
    assert (h == g).all()
    C = X[:, F.columns(names, 'classical')]
    for name, d in DOSES.items():
        for s in SEEDS:
            r = np.random.default_rng([7, s, int(10 * d)])
            keep = np.zeros(len(g), bool)
            for u, t in zip(ug, r.permutation(np.linspace(-1, 1, len(ug)))):
                for l, n in enumerate(quota(np.exp(d * t * (np.arange(1, 6) - 3))), 1):
                    keep[r.choice(np.where((g == u) & (lev == l))[0], n, replace=False)] = True
            assert keep.sum() == 81 * SIZE
            out[f'{name}-s{s}'] = keep
            print(name, s, 'median share of the 11 classical metrics between the pools', round(float(np.median([P.share(c, g[keep]) for c in C[keep].T])), 3))
    np.savez_compressed(ROWS, **out)
    print('ROWS DONE', len(out))


def relative(y, g):
    return y - F.pool_mean(y, g) + y.mean()


def halves(X, names, g):
    """Pools of PIPAL by the distance of their mean classical metrics from the average pool (standardised); no rating."""
    C = X[:, F.columns(names, 'classical')]
    Z = (C - C.mean(0)) / C.std(0)
    ug = np.unique(g)
    M = np.array([Z[g == u].mean(0) for u in ug])
    far = np.argsort(np.sqrt(((M - M.mean(0)) ** 2).mean(1)), kind='stable')
    n = len(ug) // 2
    return {'near': np.isin(g, ug[far[:n]]), 'far': np.isin(g, ug[far[-n:]])}


def features():
    X, names, g = F.table('kadid10k')
    y = F.ratings('kadid10k')
    Xp, yp, gp, np_ = F.train_rows()
    tg = {n: F.table(n) for n in NEW}
    done = dict(np.load(FEATS)) if os.path.exists(FEATS) else {}
    jobs = []
    with np.load(ROWS) as z:
        for d in DOSES:
            for s in SEEDS:
                k = z[f'{d}-s{s}']
                jobs += [(f'rel-{d}', s, X[k], relative(y[k], g[k]), g[k], names), (f'abs-{d}', s, X[k], y[k], g[k], names)]
    for h, k in halves(Xp, np_, gp).items():
        print('PIPAL', h, len(np.unique(gp[k])), 'pools, median share of the classical metrics between them',
              round(float(np.median([P.share(c, gp[k]) for c in Xp[k][:, F.columns(np_, 'classical')].T])), 3))
        jobs += [(f'pipal-{h}', s, Xp[k], yp[k], gp[k], np_) for s in SEEDS]
    for what, s, A, b, h, nm in jobs:
        for c, cols in (('full', 'base'), ('classical', 'classical')):
            for form in ('usual', 'mundlak'):
                tag = f'trees-{c}-{form}-{what}-s{s}'
                if all(f'{tag}_{n}' in done for n in NEW):
                    continue
                U, v, tf = F.prepare(A[:, F.columns(nm, cols)], b, h, form)
                f = F.fit('trees', U, v, s, None, None)
                for n in NEW:
                    done[f'{tag}_{n}'] = f(tf(tg[n][0][:, F.columns(tg[n][1], cols)], tg[n][2], 'pair'))
                    assert np.isfinite(done[f'{tag}_{n}']).all()
        np.savez(FEATS + '.tmp.npz', **done)
        os.replace(FEATS + '.tmp.npz', FEATS)
        print(what, s, flush=True)
    print('FEATURES DONE', len(done), 'score vectors', flush=True)


def load_scores():
    Q = {}
    with np.load(FEATS) as z:
        for k in z.files:
            tag, n = k.rsplit('_', 1)
            Q.setdefault(tag[:-3], {}).setdefault(n, []).append(z[k])
    for a in NETS:
        for n in NEW:
            f = [T.forms(f'f7-{a}-s{s}', n) for s in SEEDS]
            for form in ('plain', 'anchored'):
                Q.setdefault(f'net-{a}' + ('' if form == NETS[a] else f' {form}'), {})[n] = [v[form] for v in f]
    assert all(set(d) == set(NEW) and all(len(v) == len(SEEDS) for v in d.values()) for d in Q.values())
    return Q


def boot(Q, arms, y, g, seed):
    """SROCC per draw of whole references and per arm (mean over the random states); the same draws for all arms."""
    from scipy.stats import rankdata
    ug = np.unique(g)
    where, A = [np.where(g == u)[0] for u in ug], np.column_stack([v for a in arms for v in Q[a]])

    def cor(r):
        R, t = rankdata(A[r], axis=0), rankdata(y[r])
        R, t = R - R.mean(0), t - t.mean()
        return ((t @ R) / np.sqrt((t @ t) * (R * R).sum(0))).reshape(len(arms), -1).mean(1)
    rng = np.random.default_rng(seed)
    return cor(np.arange(len(g))), np.array([cor(np.concatenate([where[j] for j in rng.integers(0, len(ug), len(ug))])) for _ in range(T.DRAWS)])


def tests(Q, y, g):
    arms = list(Q)
    B = {n: boot({a: Q[a][n] for a in arms}, arms, y[n], g[n], [0, i]) for i, n in enumerate(NEW)}

    def one(c):
        w = np.array([c.get(a, 0) for a in arms], float)
        assert set(c) <= set(arms)
        per = {n: dict(diff=float(B[n][0] @ w), ci95=P.ci(B[n][1] @ w)) for n in NEW}
        d = np.mean([B[n][1] @ w for n in NEW], 0)
        return dict(diff=float(np.mean([v['diff'] for v in per.values()])), ci95=P.ci(d),
                    p=float(min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (T.DRAWS + 1))), per_db=per)
    prim = {k: one(c) for k, c in PRIMARY.items()}
    for k, p in zip(prim, T.holm([t['p'] for t in prim.values()])):
        prim[k].update(p_holm=p, confirmed=bool(p < .05 and prim[k]['diff'] > 0))
    sec = {}
    for c in ('full', 'classical'):
        for w in [f'{l}-{d}' for l in ('rel', 'abs') for d in DOSES] + ['pipal-near', 'pipal-far']:
            sec[f'trees {c}, {w}: mundlak - usual'] = one({f'trees-{c}-mundlak-{w}': 1, f'trees-{c}-usual-{w}': -1})
        for d in DOSES:
            sec[f'trees {c}, usual, {d}: absolute - relative'] = one({f'trees-{c}-usual-abs-{d}': 1, f'trees-{c}-usual-rel-{d}': -1})
    for d in ('d0', 'd10'):
        sec[f'network, rel, {d}: complete design - usual'] = one({f'net-within-rel-{d}': 1, f'net-usual-rel-{d}': -1})
        sec[f'network, rel, {d}: anchored - plain, usual loss'] = one({f'net-usual-rel-{d} anchored': 1, f'net-usual-rel-{d}': -1})
        sec[f'network, rel, {d}: loss alone, both anchored'] = one({f'net-within-rel-{d}': 1, f'net-usual-rel-{d} anchored': -1})
        sec[f'network, usual, {d}: absolute - relative'] = one({f'net-usual-abs-{d}': 1, f'net-usual-rel-{d}': -1})
    return prim, sec, {a: {n: float(B[n][0][i]) for n in NEW} for i, a in enumerate(arms)}


def score():
    assert not os.path.exists(TESTS), f'{TESTS} exists: scored once'
    Q = load_scores()  # fails here if anything is missing; no rating of a target has been read
    with open(os.path.join(OUT, 'scorings.log'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} dose F7 live,csiq,tid2013 final\n')
    prim, sec, tab = tests(Q, {n: F.ratings(n) for n in NEW}, {n: F.table(n)[2] for n in NEW})
    json.dump(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), draws=T.DRAWS, seeds=SEEDS, primary=prim, secondary=sec, srocc=tab), open(TESTS, 'w'), indent=1)
    for a, v in tab.items():
        print(f'{a:40s}', ' '.join(f'{n} {x:.4f}' for n, x in v.items()), f'mean {np.mean(list(v.values())):.4f}')
    for k, t in {**prim, **sec}.items():
        print(k, json.dumps(t))
    print('SCORE DONE')


def selftest():
    T.DRAWS = 300  # the smallest p is 2 / 301, times 5 below .05
    assert quota(np.ones(5)).tolist() == [10] * 5 and (quota(np.exp(np.arange(5.))) == quota(np.exp(-np.arange(5.)))[::-1]).all()
    rng, g = np.random.default_rng(0), {n: np.repeat(np.arange(25), 30) for n in NEW}
    y = {n: rng.normal(size=750) for n in NEW}
    r = relative(y['live'], g['live'])
    assert abs(F.pool_mean(r, g['live']) - y['live'].mean()).max() < 1e-12
    bad = lambda a: 'usual' in a and ('rel-d10' in a or 'far' in a)
    names = [f'trees-{c}-{f}-{w}' for c in ('full', 'classical') for f in ('usual', 'mundlak') for w in [f'{l}-{d}' for l in ('rel', 'abs') for d in DOSES] + ['pipal-near', 'pipal-far']]
    names += [f'net-{a}' for a in NETS] + [f'net-{a} {"plain" if f == "anchored" else "anchored"}' for a, f in NETS.items()]
    Q = {a: {n: [y[n] + (1. if bad(a) else .4) * rng.normal(size=750) for _ in SEEDS] for n in NEW} for a in names}
    prim, sec, tab = tests(Q, y, g)
    assert all(t['confirmed'] for t in prim.values()), prim
    a = names[0]
    assert abs(tab[a]['live'] - np.mean([srocc(v, y['live']) for v in Q[a]['live']])) < 1e-12
    print('SELFTEST PASSED')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) == 2 else ''
    if what not in ('rows', 'features', 'score', 'selftest'):
        raise SystemExit(__doc__)
    dict(rows=rows, features=features, score=score, selftest=selftest)[what]()
