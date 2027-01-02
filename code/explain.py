"""Tests F13 (when does the anchor help?) and F14 (two vision transformers), protocol: results/exp/design_freeze.md, 2027-01-02, after F12.

python explain.py levels     no rating: the mild and the strong half of each database, checked with HaarPSI
python explain.py score13    stored scores only, once -> f13_tests.json
python explain.py score14    after run_f14.sh, once -> f14_tests.json
python explain.py selftest   made-up numbers"""
import os
import re
import sys
import json
import time
import itertools
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_tests as T
import feature_model as F
import pool_effect as P
import dose as D
from final_tests import OUT, SEEDS

LEVELED = ('csiq', 'tid2013', 'kadid10k', 'cidiq')  # the level of the distortion is the last number of the file name
EIGHT = ('live', 'csiq', 'tid2013', 'kadid10k', 'vclfer', 'livem', 'cid22', 'cidiq')
STORE = {'vclfer': 'f10_nets_vclfer.npz', 'livem': 'f10_nets_livem.npz', 'cid22': 'f12_nets_cid22.npz', 'cidiq': 'f12_nets_cidiq.npz'}
ARMS = {'TOPIQ': [f'f1-tq-usual-s{s}' for s in SEEDS], 'ConvNeXt': [f'f1-cx-usual-s{s}' for s in SEEDS], 'public TOPIQ': ['f1-public'], 'AHIQ': ['ahiq']}
VITS = {'DINOv2': 'f14-dinos-usual', 'CLIP': 'f14-clipb-usual'}


def scores(tag, db):
    """Plain score s(D, R) and s(R, R)."""
    if db in STORE and not tag.startswith('f14'):
        with np.load(os.path.join(OUT, STORE[db])) as z:
            return z[f'{tag}|q'], z[f'{tag}|rr']
    if tag == 'ahiq':
        import replication as R5
        with np.load(R5.AHIQ) as z:
            return z[f's_{db}'], z[f'rr_{db}']
    f = T.forms(tag, db)
    return f['plain'], f['plain'] - f['anchored']


def level(db):
    from poolfr import load_db
    return np.array([int(re.search(r'(\d+)\.\w+$', i['dist']).group(1)) for i in load_db(db)])


def halves(db):
    v = level(db)
    return {'mild': v <= 2, 'strong': v >= v.max() - 1}


def refs(db):
    from poolfr import load_db
    return np.array([i['ref_id'] for i in load_db(db)])


def levels():
    for db in LEVELED:
        if db == 'cidiq':
            h = np.load(os.path.join(OUT, STORE[db]))['HaarPSI|q']
        else:
            X, names, _ = F.table(db)
            h = X[:, names.index('pix_haarpsi')]
        v, H = level(db), halves(db)
        print(db, 'levels', dict(zip(*np.unique(v, return_counts=True))), 'mean HaarPSI per level', [round(float(h[v == u].mean()), 3) for u in np.unique(v)])
        assert h[H['mild']].mean() > h[H['strong']].mean() and not (H['mild'] & H['strong']).any()
    print('LEVELS AS EXPECTED')


def ratio(q, rr, g):
    """Spread of the level between references against the spread of the anchored score. No rating."""
    return float(np.std([rr[g == u][0] for u in np.unique(g)]) / np.std(q - rr))


def entry(d, draws):
    return dict(diff=float(d), ci95=P.ci(draws), p=float(min(1.0, 2 * (1 + min((draws <= 0).sum(), (draws >= 0).sum())) / (T.DRAWS + 1))))


def holm(prim):
    for k, p in zip(prim, T.holm([t['p'] for t in prim.values()])):
        prim[k].update(p_holm=p, confirmed=bool(p < .05 and prim[k]['diff'] > 0))


def tests13(S, y, g, H):
    """S[arm][db] = list of (q, rr)."""
    prim, sec, table = {}, {}, {}
    for n, a in enumerate(('TOPIQ', 'ConvNeXt', 'public TOPIQ')):
        per, tot = {}, []
        for k, db in enumerate(LEVELED):
            half = {}
            for h, m in H[db].items():  # the same draws of references in both halves
                half[h] = D.boot({'a': [(q - r)[m] for q, r in S[a][db]], 'p': [q[m] for q, _ in S[a][db]]}, ['a', 'p'], y[db][m], g[db][m], [0, k])
            gain = {h: (B[0][0] - B[0][1], B[1][:, 0] - B[1][:, 1]) for h, B in half.items()}
            per[db] = {**{h: float(v[0]) for h, v in gain.items()}, 'diff': float(gain['mild'][0] - gain['strong'][0]), 'ci95': P.ci(gain['mild'][1] - gain['strong'][1]),
                       'srocc plain': {h: float(B[0][1]) for h, B in half.items()}}
            tot.append(gain['mild'][1] - gain['strong'][1])
        prim[f'V{n + 1}'] = dict(arm=a, **entry(np.mean([v['diff'] for v in per.values()]), np.mean(tot, 0)), per_db=per)
    from scipy.stats import rankdata
    for a in ARMS:
        for db in EIGHT:
            gain = np.mean([T.srocc(q - r, y[db]) - T.srocc(q, y[db]) for q, r in S[a][db]])
            other = {u: v for u, v in zip(np.unique(g[db]), np.roll(np.unique(g[db]), 1))}  # placebo: the level of another reference
            pl = []
            for q, r in S[a][db]:
                of = {u: r[g[db] == u][0] for u in other}
                pl.append(T.srocc(q - np.array([of[other[u]] for u in g[db]]), y[db]) - T.srocc(q, y[db]))
            table.setdefault(a, {})[db] = dict(ratio=float(np.mean([ratio(q, r, g[db]) for q, r in S[a][db]])), gain=float(gain), placebo=float(np.mean(pl)))
    z = lambda key: np.array([(lambda r: (r - r.mean()) / np.linalg.norm(r - r.mean()))(rankdata([table[a][db][key] for db in EIGHT])) for a in ARMS])
    R, G = z('ratio'), z('gain')
    obs = float((R * G).sum(1).mean())
    perm = np.array(list(itertools.permutations(range(len(EIGHT)))))  # one permutation of the databases for all networks
    null = np.mean([G[i][perm] @ R[i] for i in range(len(R))], 0)
    prim['V4'] = dict(diff=obs, p=float((np.abs(null) >= abs(obs) - 1e-12).mean()), per_arm={a: float(v) for a, v in zip(ARMS, (R * G).sum(1))}, permutations=len(perm))
    holm(prim)
    sec['placebo, mean change over networks and databases'] = float(np.mean([v['placebo'] for t in table.values() for v in t.values()]))
    return prim, sec, table


def tests14(S, y, g):
    prim, sec = {}, {}
    B = {(a, db): D.boot({'a': [q - r for q, r in S[a][db]], 'p': [q for q, _ in S[a][db]]}, ['a', 'p'], y[db], g[db], [0, k]) for a in VITS for k, db in enumerate(EIGHT)}
    for n, a in enumerate(VITS):
        for name, dbs, out in ((f'W{n + 1}', EIGHT, prim), (f'{a}: LIVE, CSIQ, TID2013, KADID-10k', EIGHT[:4], sec), (f'{a}: VCL@FER, LIVE-MD, CID22, CID:IQ', EIGHT[4:], sec)):
            out[name] = dict(arm=a, **entry(np.mean([B[a, db][0][0] - B[a, db][0][1] for db in dbs]), np.mean([B[a, db][1][:, 0] - B[a, db][1][:, 1] for db in dbs], 0)),
                             per_db={db: dict(plain=float(B[a, db][0][1]), anchored=float(B[a, db][0][0]), ci95=P.ci(B[a, db][1][:, 0] - B[a, db][1][:, 1])) for db in dbs})
    holm(prim)
    return prim, sec


def write(name, what, res):
    path = os.path.join(OUT, name)
    json.dump(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), draws=T.DRAWS, **res), open(path, 'w'), indent=1)
    for k, v in res.items():
        for a, t in v.items():
            print(k, a, json.dumps(t))
    print('SCORE DONE', what)


def start(name, what, dbs):
    assert not os.path.exists(os.path.join(OUT, name)), f'{name} exists: scored once'
    with open(os.path.join(OUT, 'scorings.log'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} explain {what} {",".join(dbs)} final\n')
    return {n: F.ratings(n) for n in dbs}


def score13():
    levels()
    S, g, H = {a: {db: [scores(t, db) for t in tags] for db in EIGHT} for a, tags in ARMS.items()}, {n: refs(n) for n in EIGHT}, {n: halves(n) for n in LEVELED}
    prim, sec, table = tests13(S, start('f13_tests.json', 'F13', EIGHT), g, H)
    write('f13_tests.json', 'F13', dict(primary=prim, secondary=sec, table=table))


def score14():
    S, g = {a: {db: [scores(f'{t}-s{s}', db) for s in SEEDS] for db in EIGHT} for a, t in VITS.items()}, {n: refs(n) for n in EIGHT}
    prim, sec = tests14(S, start('f14_tests.json', 'F14', EIGHT), g)
    write('f14_tests.json', 'F14', dict(primary=prim, secondary=sec))


def selftest():
    T.DRAWS = 400
    rng, n = np.random.default_rng(0), 400
    g = {db: np.repeat(np.arange(20), 20) for db in EIGHT}
    lv = np.tile(np.repeat(np.arange(1, 6), 4), 20)
    y = {db: -lv + .3 * rng.normal(size=n) for db in EIGHT}
    H = {db: {'mild': lv <= 2, 'strong': lv >= 4} for db in LEVELED}
    size = dict(zip(EIGHT, np.linspace(.2, 3, 8)))  # the level differences between references grow from database to database

    def one(db):
        off = (size[db] * rng.normal(size=20))[g[db]]
        good = y[db] + np.where(lv >= 4, -6 * (lv - 4), 0)  # larger steps between the strong levels: offsets matter less there
        return good + off, off
    S = {a: {db: [one(db) for _ in range(3)] for db in EIGHT} for a in list(ARMS) + list(VITS)}
    prim, sec, table = tests13(S, y, g, H)
    assert all(prim[f'V{k}']['diff'] > 0 for k in (1, 2, 3)) and prim['V4']['diff'] > .7 and prim['V4']['p'] < .05, prim
    assert sec['placebo, mean change over networks and databases'] < 0 < min(v['gain'] for v in table['TOPIQ'].values())
    p, s = tests14(S, y, g)
    assert all(v['confirmed'] for v in p.values()) and len(s) == 4
    print('SELFTEST PASSED')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) == 2 else ''
    if what not in ('levels', 'score13', 'score14', 'selftest'):
        raise SystemExit(__doc__)
    globals()[what]()
