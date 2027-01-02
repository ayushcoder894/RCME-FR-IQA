"""Tests F13 (when does the anchor help?) and F14 (two vision transformers), protocol: results/exp/design_freeze.md, 2027-01-02, after F12.

python explain.py levels     no rating: the mild and the strong half of each database, checked with HaarPSI
python explain.py score13    stored scores only, once -> f13_tests.json
python explain.py score14    after run_f14.sh, once -> f14_tests.json
python explain.py score15    after run_f15.sh, once -> f15_tests.json       (F15: anchor in the training or afterwards; protocol after F14)
python explain.py score16    stored scores only, once -> f16_tests.json    (F16: how much of s(R, R) is subtracted)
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
    if db in STORE and not tag.startswith(('f14', 'f15')):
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


INTRAIN = {'TOPIQ': 'f15-tq-anchor', 'ConvNeXt': 'f15-cx-anchor'}
BS = (0, .25, .5, .75, 1, 1.25, 1.5)
NETS5 = {**{k: ARMS[k] for k in ('TOPIQ', 'ConvNeXt', 'public TOPIQ')}, **{k: [f'{t}-s{s}' for s in SEEDS] for k, t in VITS.items()}}


def tests15(S, y, g):
    """S[network][db] = (usual: list of (q, rr), anchor in the training: list of (q, rr))."""
    B = {(a, db): D.boot({'plain': [q for q, _ in S[a][db][0]], 'after': [q - r for q, r in S[a][db][0]], 'in': [q - r for q, r in S[a][db][1]]},
                         ['plain', 'after', 'in'], y[db], g[db], [0, k]) for a in INTRAIN for k, db in enumerate(EIGHT)}

    def one(a, i, j, dbs=EIGHT):
        return dict(arm=a, **entry(np.mean([B[a, db][0][i] - B[a, db][0][j] for db in dbs]), np.mean([B[a, db][1][:, i] - B[a, db][1][:, j] for db in dbs], 0)),
                    per_db={db: dict(diff=float(B[a, db][0][i] - B[a, db][0][j]), ci95=P.ci(B[a, db][1][:, i] - B[a, db][1][:, j])) for db in dbs})
    prim = {**{f'Y{n + 1}': one(a, 1, 2) for n, a in enumerate(INTRAIN)}, **{f'Y{n + 3}': one(a, 2, 0) for n, a in enumerate(INTRAIN)}}
    holm(prim)
    rest = [db for db in EIGHT if db != 'cid22']
    sec = {**{f'{a}: after - in training, without CID22': one(a, 1, 2, rest) for a in INTRAIN}, **{f'{a}: in training - plain, without CID22': one(a, 2, 0, rest) for a in INTRAIN}}
    return prim, sec, {a: {db: dict(zip(('plain', 'after', 'in training'), map(float, B[a, db][0]))) for db in EIGHT} for a in INTRAIN}


def tests16(S, y, g):
    """S[network][db] = list of (q, rr)."""
    B = {(a, db): D.boot({b: [q - b * r for q, r in S[a][db]] for b in BS}, list(BS), y[db], g[db], [0, k]) for a in NETS5 for k, db in enumerate(EIGHT)}
    one, half, more = BS.index(1), BS.index(.5), BS.index(1.5)

    def diff(j, nets=NETS5, dbs=EIGHT):
        return entry(np.mean([B[a, db][0][one] - B[a, db][0][j] for a in nets for db in dbs]), np.mean([B[a, db][1][:, one] - B[a, db][1][:, j] for a in nets for db in dbs], 0))
    prim = {'X1': diff(half), 'X2': diff(more)}
    holm(prim)
    rest = [db for db in EIGHT if db != 'cid22']
    sec = {'b = 1 minus b = 0.5, without CID22': diff(half, dbs=rest), 'b = 1 minus b = 1.5, without CID22': diff(more, dbs=rest),
           **{f'{a}: b = 1 minus b = {BS[j]}': diff(j, nets=[a]) for a in NETS5 for j in (half, more)}}
    curve = {a: {db: dict(zip(map(str, BS), map(float, B[a, db][0]))) for db in EIGHT} for a in NETS5}
    curve['mean of all'] = {name: {str(b): float(np.mean([curve[a][db][str(b)] for a in NETS5 for db in dbs])) for b in BS} for name, dbs in (('eight', EIGHT), ('without CID22', rest))}
    return prim, sec, curve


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


def score15():
    S = {a: {db: ([scores(t, db) for t in ARMS[a]], [scores(f'{n}-s{s}', db) for s in SEEDS]) for db in EIGHT} for a, n in INTRAIN.items()}
    g = {n: refs(n) for n in EIGHT}
    prim, sec, table = tests15(S, start('f15_tests.json', 'F15', EIGHT), g)
    write('f15_tests.json', 'F15', dict(primary=prim, secondary=sec, table=table))


def score16():
    S, g = {a: {db: [scores(t, db) for t in tags] for db in EIGHT} for a, tags in NETS5.items()}, {n: refs(n) for n in EIGHT}
    prim, sec, curve = tests16(S, start('f16_tests.json', 'F16', EIGHT), g)
    write('f16_tests.json', 'F16', dict(primary=prim, secondary=sec, curve=curve))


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
    worse = lambda c: [(q + .6 * rng.normal(size=n), r) for q, r in c]
    p, s, t = tests15({a: {db: (S[a][db], worse(S[a][db])) for db in EIGHT} for a in INTRAIN}, y, g)
    assert list(p) == ['Y1', 'Y2', 'Y3', 'Y4'] and all(v['confirmed'] for v in p.values()) and len(s) == 4 and t['TOPIQ']['cid22']['plain'] < t['TOPIQ']['cid22']['after']
    p, s, c = tests16({a: {db: [one(db) for _ in range(3)] for db in EIGHT} for a in NETS5}, y, g)
    assert all(v['confirmed'] for v in p.values()) and max(c['mean of all']['eight'], key=c['mean of all']['eight'].get) == '1' and len(s) == 12
    print('SELFTEST PASSED')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) == 2 else ''
    if what not in ('levels', 'score13', 'score14', 'score15', 'score16', 'selftest'):
        raise SystemExit(__doc__)
    globals()[what]()
