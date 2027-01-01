"""Final test F5: the findings of F1 and F3 on a second pool-relative training database and on a second published network
(protocol: results/exp/design_freeze.md, 2027-01-01).

python replication.py ahiq       (GPU) the public AHIQ network (trained on PIPAL): s(D, R) and s(R, R) -> f5_ahiq.npz; no rating is read
python replication.py features   (TabPFN environment) feature models fitted on TID2013 -> f5_features.npz; no rating of a target is read
python replication.py score      scores everything once -> f5_tests.json
python replication.py selftest   forms and bookkeeping on made-up numbers
The networks trained on TID2013 (f5-*) come from poolfr.py, started by code/server/run_f5.sh."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_tests as T
import feature_model as F
from final_tests import OUT, SEEDS, srocc

AHIQ, FEATS, TESTS = (os.path.join(OUT, f) for f in ('f5_ahiq.npz', 'f5_features.npz', 'f5_tests.json'))
NEW = ('csiq', 'kadid10k')  # targets of everything trained on TID2013; LIVE is left out, it shares Kodak photographs with TID2013
NETS = {'f5-tq-usual': 'plain', 'f5-tq-within': 'anchored', 'f5-cx-usual': 'plain', 'f5-cx-within': 'anchored'}
CONTROL = 'f5-kadid-public'  # public TOPIQ-FR weights trained on KADID-10k (absolute ratings)
ARMS = [(r, c, f) for r in ('trees', 'tabpfn') for c in ('full', 'classical') for f in ('usual', 'mundlak', 'centred')]
TARGETS = {**{a: NEW for a in NETS}, 'ahiq': ('live', 'csiq', 'tid2013', 'kadid10k'), CONTROL: ('live', 'csiq', 'tid2013'),
           **{f'{r}-{c}-{f}': NEW for r, c, f in ARMS}}
TESTED = {'J1': ('f5-tq-within anchored', 'f5-tq-usual plain', NEW), 'J2': ('f5-cx-within anchored', 'f5-cx-usual plain', NEW),
          'J3': ('ahiq anchored', 'ahiq plain', ('live', 'csiq')), 'J4': ('trees-full-mundlak', 'trees-full-usual', NEW)}
SECOND = {'TOPIQ, TID2013: anchored - plain, usual loss': ('f5-tq-usual anchored', 'f5-tq-usual plain', NEW),
          'TOPIQ, TID2013: loss alone, both anchored': ('f5-tq-within anchored', 'f5-tq-usual anchored', NEW),
          'ConvNeXt, TID2013: anchored - plain, usual loss': ('f5-cx-usual anchored', 'f5-cx-usual plain', NEW),
          'ConvNeXt, TID2013: loss alone, both anchored': ('f5-cx-within anchored', 'f5-cx-usual anchored', NEW),
          'AHIQ: anchored - plain, TID2013': ('ahiq anchored', 'ahiq plain', ('tid2013',)),
          'AHIQ: anchored - plain, KADID-10k': ('ahiq anchored', 'ahiq plain', ('kadid10k',)),
          'control, TOPIQ trained on KADID-10k: anchored - plain, LIVE and CSIQ': (f'{CONTROL} anchored', f'{CONTROL} plain', ('live', 'csiq')),
          'control, TOPIQ trained on KADID-10k: anchored - plain, TID2013': (f'{CONTROL} anchored', f'{CONTROL} plain', ('tid2013',)),
          **{f'{r}, {c} features: {f} - usual': (f'{r}-{c}-{f}', f'{r}-{c}-usual', NEW) for r, c, f in ARMS if f != 'usual' and (r, c, f) != ('trees', 'full', 'mundlak')}}


def ahiq():
    import torch
    import pyiqa
    from features import load_rgb, to_t
    from poolfr import load_db
    m = pyiqa.create_metric('ahiq', device='cuda', as_loss=False)
    done = dict(np.load(AHIQ)) if os.path.exists(AHIQ) else {}
    for db in TARGETS['ahiq']:
        if f's_{db}' in done:
            continue
        its = [{k: v for k, v in i.items() if k != 'score'} for i in load_db(db)]
        s, rr, t = np.full(len(its), np.nan), {}, time.time()
        with torch.no_grad():
            for j, i in enumerate(its):
                R = load_rgb(i['ref'])
                D = load_rgb(i['dist'])
                assert R.size == D.size, i['dist']
                if i['ref'] not in rr:
                    x = to_t(R)
                    rr[i['ref']] = float(m(x, x).item())
                s[j] = float(m(to_t(D), to_t(R)).item())
                if j % 1000 == 999:
                    print(f'{db} {j + 1}/{len(its)} {time.time() - t:.0f}s', flush=True)
        r = np.array([rr[i['ref']] for i in its])
        assert np.isfinite(s).all() and np.isfinite(r).all()
        done.update({f's_{db}': s, f'rr_{db}': r})
        np.savez(AHIQ + '.tmp.npz', **done)
        os.replace(AHIQ + '.tmp.npz', AHIQ)
    print('AHIQ DONE', flush=True)


def features():
    """Settings of F3, nothing is chosen again: 57 features or 11 classical metrics; TabPFN with 2,500 rows and 16 members."""
    cols, rows, members = F.SETTINGS[json.load(open(F.SET))['chosen']]
    X, names, g = F.table('tid2013')
    y, tg = F.ratings('tid2013'), {n: F.table(n) for n in NEW}
    done = dict(np.load(FEATS)) if os.path.exists(FEATS) else {}
    for r, c, form in ARMS:
        which = cols if c == 'full' else c
        A, b, tf = F.prepare(X[:, F.columns(names, which)], y, g, form)
        for s in SEEDS:
            if all(f'{r}-{c}-{form}-s{s}_{n}' in done for n in NEW):
                continue
            t, f = time.time(), F.fit(r, A, b, s, rows, members)
            for n in NEW:
                Xt, nt, gt = tg[n]
                done[f'{r}-{c}-{form}-s{s}_{n}'] = f(tf(Xt[:, F.columns(nt, which)], gt, 'pair'))
                assert np.isfinite(done[f'{r}-{c}-{form}-s{s}_{n}']).all()
            np.savez(FEATS + '.tmp.npz', **done)
            os.replace(FEATS + '.tmp.npz', FEATS)
            print(f'{r} {c} {form} seed {s} ({time.time() - t:.0f}s)', flush=True)
    print('FEATURES DONE', len(done), 'score vectors', flush=True)


def load_scores():
    """{arm and form: {database: list of score vectors}}"""
    Q = {}
    for a in list(NETS) + [CONTROL]:
        for n in TARGETS[a]:
            f = [T.forms(t, n) for t in ([a] if a == CONTROL else [f'{a}-s{s}' for s in SEEDS])]
            for form in ('plain', 'anchored'):
                Q.setdefault(f'{a} {form}', {})[n] = [v[form] for v in f]
    with np.load(AHIQ) as z:
        for n in TARGETS['ahiq']:
            Q.setdefault('ahiq plain', {})[n] = [z[f's_{n}']]
            Q.setdefault('ahiq anchored', {})[n] = [z[f's_{n}'] - z[f'rr_{n}']]
    with np.load(FEATS) as z:
        for r, c, f in ARMS:
            Q[f'{r}-{c}-{f}'] = {n: [z[f'{r}-{c}-{f}-s{s}_{n}'] for s in SEEDS] for n in NEW}
    return Q


def tests(Q, y, g):
    run = lambda D: {k: dict(a=a, b=b, **T.compare(Q[a], Q[b], y, g, d)) for k, (a, b, d) in D.items()}
    P = run(TESTED)
    for k, p in zip(P, T.holm([t['p'] for t in P.values()])):
        P[k]['p_holm'] = p
        P[k]['passed'] = bool(P[k]['diff'] > 0 and p < .05 and min(v['diff'] for v in P[k]['per_db'].values()) >= -.005)
    return P, run(SECOND)


def score():
    from scipy.stats import pearsonr
    from run_exp import metrics
    assert not os.path.exists(TESTS), f'{TESTS} exists: scored once'
    Q = load_scores()  # fails here if anything is missing; no rating has been read
    with open(os.path.join(OUT, 'scorings.log'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} replication F5 live,csiq,tid2013,kadid10k final\n')
    dbs = ('live', 'csiq', 'tid2013', 'kadid10k')
    y, g, tab = {n: F.ratings(n) for n in dbs}, {n: F.table(n)[2] for n in dbs}, {}
    for a, d in Q.items():
        for n, vs in d.items():
            ug, rows = np.unique(g[n]), []
            for v in vs:
                assert len(v) == len(y[n]) and np.isfinite(v).all()
                qm, ym = [np.array([w[g[n] == u].mean() for u in ug]) for w in (v, y[n])]
                m = metrics(v, y[n], mapped=True)
                rows.append(dict(srocc=m['srocc'], plcc=m['plcc'], removed=srocc(v - F.pool_mean(v, g[n]), y[n]),
                                 inside=float(np.mean([srocc(v[g[n] == u], y[n][g[n] == u]) for u in ug])), levels=float(pearsonr(qm, ym)[0])))
            tab[f'{a} {n}'] = dict({k: float(np.mean([r[k] for r in rows])) for k in rows[0]}, seeds=rows)
    P, S = tests(Q, y, g)
    json.dump(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), draws=T.DRAWS, seeds=SEEDS, primary=P, secondary=S, table=tab), open(TESTS, 'w'), indent=1)
    print(f'{"arm and database":40s} SROCC  PLCC   pool mean removed  inside  levels')
    for k, v in tab.items():
        print(f'{k:40s} {v["srocc"]:.4f} {v["plcc"]:.4f} {v["removed"]:.4f} {v["inside"]:.4f} {v["levels"]:+.3f}  seeds {[round(r["srocc"], 4) for r in v["seeds"]]}')
    for k, t in {**P, **S}.items():
        print(k, json.dumps(t))
    print('SCORE DONE')


def selftest():
    T.DRAWS = 300  # the smallest p is 2 / 301, times 4 below .05
    rng, dbs = np.random.default_rng(0), ('live', 'csiq', 'tid2013', 'kadid10k')
    g = {n: np.repeat(np.arange(25), 20) for n in dbs}
    y = {n: rng.normal(size=500) for n in dbs}
    names = {x for D in (TESTED, SECOND) for a, b, _ in D.values() for x in (a, b)}
    good = lambda x: x.endswith(('anchored', 'mundlak', 'centred'))
    Q = {x: {n: [y[n] + (.3 if good(x) else .9) * rng.normal(size=500) for _ in SEEDS] for n in dbs} for x in names}
    P, S = tests(Q, y, g)
    assert all(t['passed'] for t in P.values()) and len(S) == 8 + 2 * 2 * 2 - 1
    for D in (TESTED, SECOND):
        for a, b, d in D.values():
            assert all(set(d) <= set(TARGETS[x.split(' ')[0]]) for x in (a, b)), (a, b, d)
    print('SELFTEST PASSED')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) == 2 else ''
    if what not in ('ahiq', 'features', 'score', 'selftest'):
        raise SystemExit(__doc__)
    dict(ahiq=ahiq, features=features, score=score, selftest=selftest)[what]()
