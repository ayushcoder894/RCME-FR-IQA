"""Final test F3: the feature model in the Mundlak form with an in-context regressor (protocol: results/exp/design_freeze.md, 2027-01-01).

python feature_model.py export     (laptop) feature tables without ratings -> results/exp/poolfr/features.npz
python feature_model.py check      row order of the tables against the loaders, no rating is used
python feature_model.py dev        (GPU) choice of the setting on KADID-10k (development target) -> f3_dev.json
python feature_model.py fit        (GPU) all arms, seeds 1 to 3: scores of the targets -> f3_scores.npz; no rating of a target is read
python feature_model.py score      scores everything once -> f3_tests.json
python feature_model.py selftest   the forms on made-up numbers, no rating is read

Fitted on the PIPAL training references (197, without A0165). With x the features of a pair, m the mean of x over its pool, m0 the average
of m over the training pools, y the rating:
  usual    f(x) -> y
  mundlak  f(x, m) -> y        pair mode: f(x, m0), one pair is enough; own-pool mode: f(x, m of the target pool)
  centred  f(x - m) -> y - mean of y in the pool        pair mode: f(x - m0)
Regressors: tabpfn (TabPFN v2, frozen, the training rows are its context) and trees (ExtraTrees with the settings of the exploration)."""
import os
import sys
import json
import time
import pickle
import numpy as np

os.environ.setdefault('TABPFN_DISABLE_TELEMETRY', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_tests as T
from final_tests import OUT, SEEDS, srocc

FEAT, SET = os.path.join(OUT, 'features.npz'), os.path.join(OUT, 'f3_dev.json')
SCORES, TESTS = os.path.join(OUT, 'f3_scores.npz'), os.path.join(OUT, 'f3_tests.json')
DBS = ('pipal', 'live', 'csiq', 'tid2013', 'kadid10k')
TARGETS = ('live', 'csiq', 'tid2013', 'kadid10k')
DROP_TRAIN = 'A0165'  # the photograph of CSIQ aerial_city
SETTINGS = {'57-2500': ('base', 2500, 16), '57-10000': ('base', 10000, 8), '118-2500': ('all', 2500, 16), '118-10000': ('all', 10000, 8)}
ARMS = [(r, c, f) for r in ('tabpfn', 'trees') for c in ('full', 'classical') for f in ('usual', 'mundlak', 'centred')]


def key(dtype, path):
    return f'{dtype}/{os.path.basename(path)}'  # LIVE uses the same file names in every folder


def export():
    feat = os.path.join(T.ROOT, 'results', 'features')
    out = {}
    for db in DBS:
        names, X, first = [], [], None
        for p in ('', '_extra', '_err', '_more'):
            path = os.path.join(feat, f'{db}{p}.pkl')
            if p == '_more' and not os.path.exists(path):  # these metrics do not exist for KADID-10k
                continue
            with open(path, 'rb') as h:
                d = pickle.load(h)
            first = first or d
            assert d['files'] == first['files']
            names += list(d['names'])
            X.append(d['X'])
        assert len(set(names)) == len(names)
        out.update({f'{db}_X': np.hstack(X).astype(np.float32), f'{db}_names': np.array(names),
                    f'{db}_keys': np.array([key(t, f) for t, f in zip(first['dtype'], first['files'])])})
    np.savez_compressed(FEAT, **out)
    print({k: v.shape for k, v in out.items()}, f'{os.path.getsize(FEAT) / 1e6:.1f} MB')


def table(db):
    """Features in the order of the loader, names, pool of every row. The loader also gives the ratings; they are not passed on."""
    from poolfr import load_db
    its = load_db(db)
    with np.load(FEAT) as z:
        keys, X, names = z[f'{db}_keys'].tolist(), z[f'{db}_X'].astype(np.float64), z[f'{db}_names'].tolist()
    want = [key(i['dtype'], i['dist']) for i in its]
    assert len(set(keys)) == len(keys) and set(want) == set(keys), f'{db}: the table and the loader hold different images'
    at = {k: j for j, k in enumerate(keys)}
    return np.nan_to_num(X[[at[k] for k in want]], nan=0.0, posinf=0.0, neginf=0.0), names, np.array([i['ref_id'] for i in its])


def ratings(db):
    from poolfr import load_db
    return np.array([i['score'] for i in load_db(db)], float)


def columns(names, which):
    """base: the 57 features of the exploration. all: with the groups of error and colour statistics, 118. classical: 11 metrics without training.
    Left out everywhere: features trained on ratings of PIPAL or KADID-10k and the VGG block, as in the earlier feature models."""
    first = names[:58]  # the first extraction pass
    if which == 'classical':
        c = [n for n in first if n.startswith('pix_')]
        assert len(c) == 11
    elif which == 'base':
        c = [n for n in first if n != 'dfr_topiq_pipal']
        assert len(c) == 57
    else:
        c = [n for n in names if n.split('_')[0] in ('pix', 'dfr', 'nr', 'clip', 'dino', 'col', 'err') and n != 'dfr_topiq_pipal']
        assert len(c) == 118
    return [names.index(n) for n in c]


def pool_mean(A, g):
    A = np.asarray(A, float)
    out = np.empty_like(A)
    for u in np.unique(g):
        out[g == u] = A[g == u].mean(0)
    return out


def prepare(X, y, g, form):
    """Training inputs and targets, and a function that turns features into inputs for a mode ('pair' or 'own')."""
    M = pool_mean(X, g)
    m0 = np.mean([M[g == u][0] for u in np.unique(g)], 0)
    if form == 'usual':
        return X, y, lambda A, h, mode: A
    if form == 'mundlak':
        return np.hstack([X, M]), y, lambda A, h, mode: np.hstack([A, np.tile(m0, (len(A), 1)) if mode == 'pair' else pool_mean(A, h)])
    return X - M, y - pool_mean(y, g), lambda A, h, mode: A - (m0 if mode == 'pair' else pool_mean(A, h))


def fit(regressor, A, y, seed, rows, members):
    if regressor == 'trees':
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(300, min_samples_leaf=3, max_features=0.33, n_jobs=16, random_state=seed).fit(A, y).predict
    from tabpfn import TabPFNRegressor
    import torch
    m = TabPFNRegressor(n_estimators=members, device='cuda', random_state=seed, ignore_pretraining_limits=True, n_jobs=4, fit_mode='low_memory',
                        inference_config=dict(SUBSAMPLE_SAMPLES=rows)).fit(A, y)

    def predict(B):
        p = np.concatenate([m.predict(B[i:i + 2500]) for i in range(0, len(B), 2500)])
        torch.cuda.empty_cache()
        return p
    return predict


def train_rows():
    X, names, g = table('pipal')
    y, k = ratings('pipal'), g != DROP_TRAIN
    assert len(np.unique(g[k])) == 197
    return X[k], y[k], g[k], names


def dev():
    """KADID-10k only. One setting for all arms: the highest mean SROCC (pair mode) of the usual and the Mundlak form, seed 0."""
    X, y, g, names = train_rows()
    Xk, nk, gk = table('kadid10k')
    yk = ratings('kadid10k')
    res = json.load(open(SET)) if os.path.exists(SET) else dict(settings={})
    for s, (cols, rows, members) in SETTINGS.items():
        for form in ('usual', 'mundlak'):
            if form in res['settings'].get(s, {}):
                continue
            t = time.time()
            A, b, tf = prepare(X[:, columns(names, cols)], y, g, form)
            p = fit('tabpfn', A, b, 0, rows, members)(tf(Xk[:, columns(nk, cols)], gk, 'pair'))
            assert np.isfinite(p).all()
            res['settings'].setdefault(s, {})[form] = srocc(p, yk)
            json.dump(res, open(SET, 'w'), indent=1)
            print(f'{s} {form}: KADID-10k SROCC {srocc(p, yk):.4f} ({time.time() - t:.0f}s)', flush=True)
    res['chosen'] = max(SETTINGS, key=lambda s: np.mean([res['settings'][s][f] for f in ('usual', 'mundlak')]))
    json.dump(res, open(SET, 'w'), indent=1)
    print('chosen:', res['chosen'], '\nDEV DONE', flush=True)


def fit_all():
    """Every arm and seed; can be started again, finished parts are kept."""
    chosen = json.load(open(SET))['chosen']
    full, rows, members = SETTINGS[chosen]
    X, y, g, names = train_rows()
    tg = {n: table(n) for n in TARGETS}
    done = dict(np.load(SCORES)) if os.path.exists(SCORES) else dict(setting=np.array(chosen))
    assert str(done['setting']) == chosen
    for r, c, form in ARMS:
        which = full if c == 'full' else c
        A, b, tf = prepare(X[:, columns(names, which)], y, g, form)
        for s in SEEDS:
            want = [(n, m) for n in TARGETS for m in (('pair',) if form == 'usual' else ('pair', 'own'))]
            if all(f'{r}-{c}-{form}-{m}-s{s}_{n}' in done for n, m in want):
                continue
            t, f = time.time(), fit(r, A, b, s, rows, members)
            for n, m in want:
                Xt, nt, gt = tg[n]
                p = f(tf(Xt[:, columns(nt, which)], gt, m))
                assert np.isfinite(p).all(), (r, c, form, n, m, s)
                done[f'{r}-{c}-{form}-{m}-s{s}_{n}'] = p
            np.savez(SCORES + '.tmp.npz', **done)
            os.replace(SCORES + '.tmp.npz', SCORES)
            print(f'{r} {c} {form} seed {s} ({time.time() - t:.0f}s)', flush=True)
    print('FIT DONE', len(done) - 1, 'score vectors', flush=True)


# name: (arm a, arm b, databases); an arm is regressor-columns-form-mode, '|0' = the pool mean of the scores is removed
TESTED = {'G1': ('tabpfn-full-mundlak-pair', 'tabpfn-full-usual-pair', ('live', 'csiq')),
          'G2': ('tabpfn-full-mundlak-pair', 'tabpfn-full-usual-pair', ('tid2013',)),
          'G3': ('tabpfn-full-mundlak-own|0', 'tabpfn-full-usual-pair|0', ('tid2013',))}
SECOND = {'centred - usual, LIVE and CSIQ': ('tabpfn-full-centred-pair', 'tabpfn-full-usual-pair', ('live', 'csiq')),
          'centred - usual, TID2013': ('tabpfn-full-centred-pair', 'tabpfn-full-usual-pair', ('tid2013',)),
          'trees, Mundlak - usual, LIVE and CSIQ': ('trees-full-mundlak-pair', 'trees-full-usual-pair', ('live', 'csiq')),
          'trees, Mundlak - usual, TID2013': ('trees-full-mundlak-pair', 'trees-full-usual-pair', ('tid2013',)),
          'classical metrics, TabPFN, Mundlak - usual, LIVE and CSIQ': ('tabpfn-classical-mundlak-pair', 'tabpfn-classical-usual-pair', ('live', 'csiq')),
          'classical metrics, TabPFN, Mundlak - usual, TID2013': ('tabpfn-classical-mundlak-pair', 'tabpfn-classical-usual-pair', ('tid2013',)),
          'classical metrics, trees, Mundlak - usual, LIVE and CSIQ': ('trees-classical-mundlak-pair', 'trees-classical-usual-pair', ('live', 'csiq')),
          'classical metrics, trees, Mundlak - usual, TID2013': ('trees-classical-mundlak-pair', 'trees-classical-usual-pair', ('tid2013',)),
          'own pool against average pool, LIVE and CSIQ': ('tabpfn-full-mundlak-own', 'tabpfn-full-mundlak-pair', ('live', 'csiq'))}


def score():
    from scipy.stats import pearsonr
    from run_exp import metrics
    assert not os.path.exists(TESTS), f'{TESTS} exists: scored once'
    with np.load(SCORES) as z:
        Q = {k: z[k] for k in z.files if k != 'setting'}
        chosen = str(z['setting'])
    arms = [f'{r}-{c}-{f}-{m}' for r, c, f in ARMS for m in (('pair',) if f == 'usual' else ('pair', 'own'))]
    assert all(np.isfinite(Q[f'{a}-s{s}_{n}']).all() for a in arms for s in SEEDS for n in TARGETS)  # fails here if anything is missing
    with open(os.path.join(OUT, 'scorings.log'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} feature_model F3 live,csiq,tid2013,kadid10k final\n')
    y, g = {n: ratings(n) for n in TARGETS}, {n: table(n)[2] for n in TARGETS}

    def vec(a, n):
        p = [Q[f'{a.split("|")[0]}-s{s}_{n}'] for s in SEEDS]
        return [v - pool_mean(v, g[n]) for v in p] if a.endswith('|0') else p
    tab = {}
    for a in arms:
        for n in TARGETS:
            ug, rows = np.unique(g[n]), []
            for v in vec(a, n):
                qm, ym = [np.array([w[g[n] == u].mean() for u in ug]) for w in (v, y[n])]
                rows.append(dict(pair=metrics(v, y[n], mapped=True), removed=srocc(v - pool_mean(v, g[n]), y[n]),
                                 inside=float(np.mean([srocc(v[g[n] == u], y[n][g[n] == u]) for u in ug])), levels=float(pearsonr(qm, ym)[0])))
            tab[f'{a} {n}'] = dict(srocc=float(np.mean([r['pair']['srocc'] for r in rows])), plcc=float(np.mean([r['pair']['plcc'] for r in rows])),
                                   removed=float(np.mean([r['removed'] for r in rows])), inside=float(np.mean([r['inside'] for r in rows])),
                                   levels=float(np.mean([r['levels'] for r in rows])), seeds=rows)
    run = lambda D: {k: dict(a=a, b=b, **T.compare({n: vec(a, n) for n in d}, {n: vec(b, n) for n in d}, y, g, d)) for k, (a, b, d) in D.items()}
    tests = run(TESTED)
    for k, p in zip(tests, T.holm([t['p'] for t in tests.values()])):
        t = tests[k]
        t['p_holm'] = p
        t['passed'] = bool(t['diff'] > 0 and p < .05 and min(v['diff'] for v in t['per_db'].values()) >= -.005)
    res = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), setting=chosen, draws=T.DRAWS, seeds=SEEDS, primary=tests, secondary=run(SECOND), table=tab)
    json.dump(res, open(TESTS, 'w'), indent=1)
    print(f'setting {chosen}\n{"arm and database":46s} SROCC  PLCC   pool mean removed  inside  levels')
    for k, v in tab.items():
        print(f'{k:46s} {v["srocc"]:.4f} {v["plcc"]:.4f} {v["removed"]:.4f} {v["inside"]:.4f} {v["levels"]:+.3f}  seeds {[round(r["pair"]["srocc"], 4) for r in v["seeds"]]}')
    for k, t in {**tests, **res['secondary']}.items():
        print(k, json.dumps(t))
    print('SCORE DONE')


def selftest():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(40), 30)
    level = rng.normal(size=(40, 1))[g] * 2  # content: shifts the features of a whole pool, not the ratings
    q = rng.normal(size=(1200, 1))
    X = np.hstack([q + level, q + level + .1 * rng.normal(size=(1200, 1)), rng.normal(size=(1200, 2))])
    y = q[:, 0] - pool_mean(q, g)[:, 0]
    from sklearn.linear_model import LinearRegression
    out = {}
    for form in ('usual', 'mundlak', 'centred'):
        A, b, tf = prepare(X, y, g, form)
        m = LinearRegression().fit(A, b)
        out[form] = m.predict(tf(X, g, 'pair')), m.coef_[:4], m.predict(tf(X, g, 'own' if form != 'usual' else 'pair'))
    assert np.allclose(out['mundlak'][1], out['centred'][1])  # Mundlak: the coefficients of x equal those of the fit inside the pools
    assert np.allclose(pool_mean(out['centred'][2], g), 0) and srocc(out['mundlak'][2], y) > .99 > srocc(out['usual'][0], y)
    A, _, tf = prepare(X, y, g, 'mundlak')
    assert np.allclose(tf(X, g, 'own'), A) and np.allclose(tf(X, g, 'pair')[:, 4:], X.mean(0))
    print('SELFTEST PASSED')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) == 2 else ''
    if what == 'check':
        for n in DBS:
            X, names, g = table(n)
            print(n, X.shape, len(np.unique(g)), {w: len(columns(names, w)) for w in ('classical', 'base', 'all')}, 'finite', np.isfinite(X).all())
    elif what in ('export', 'dev', 'fit', 'score', 'selftest'):
        dict(export=export, dev=dev, fit=fit_all, score=score, selftest=selftest)[what]()
    else:
        raise SystemExit(__doc__)
