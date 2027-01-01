"""Final test F10 on the two databases kept in reserve, VCL@FER and LIVE Multiply Distorted (protocol: results/exp/design_freeze.md, 2027-01-02).

python reserve.py export          (laptop) feature tables without ratings -> f10_features.npz
python reserve.py images <db>     the images of this machine are those of the laptop (digest of all files); no rating
python reserve.py nets <db>       (GPU) all networks trained on PIPAL, from their stored weights -> f10_nets_<db>.npz; no rating is used
python reserve.py trees           (CPU) the tree models of F3, fitted again on PIPAL -> f10_trees.npz; no rating of a target is used
python reserve.py score           scores everything once -> f10_tests.json (no rating in it)
python reserve.py selftest        made-up numbers
<db>: livem or vclfer. VCL@FER may not be passed on or copied: everybody has to download it from its page under its terms."""
import os
import sys
import json
import time
import hashlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_tests as T
import feature_model as F
import pool_effect as P
import dose as D
from final_tests import OUT, SEEDS, srocc

DBS = ('vclfer', 'livem')
ROWS = {'vclfer': (552, 23), 'livem': (420, 14)}
DIGEST = os.path.join(OUT, 'f10_images.json')
FEAT, TREES, TESTS = (os.path.join(OUT, f) for f in ('f10_features.npz', 'f10_trees.npz', 'f10_tests.json'))
NETS = [f'f1-{b}-{l}-s{s}' for b in ('tq', 'cx') for l in ('usual', 'within') for s in SEEDS] + ['f1-public', 'f5-kadid-public'] \
    + [f'f8-{l}-{h}-s{s}' for l in ('usual', 'within') for h in ('near', 'far') for s in SEEDS]
CHECKED = ('f1-tq-within-s1', 'f1-cx-within-s1', 'f1-public')  # their stored CSIQ scores have to come out again
gain = lambda a, b: {a: 1, b: -1}
PRIMARY = {'R1': gain('f1-tq-within anchored', 'f1-tq-usual plain'), 'R2': gain('f1-cx-within anchored', 'f1-cx-usual plain'),
           'R3': gain('f1-public anchored', 'f1-public plain'), 'R4': gain('ahiq anchored', 'ahiq plain'),
           'R5': gain('trees-full-mundlak', 'trees-full-usual')}
SECOND = {**{f'{n}: anchored - plain, usual loss': gain(f'f1-{b}-usual anchored', f'f1-{b}-usual plain') for b, n in (('tq', 'TOPIQ'), ('cx', 'ConvNeXt'))},
          **{f'{n}: loss alone, both anchored': gain(f'f1-{b}-within anchored', f'f1-{b}-usual anchored') for b, n in (('tq', 'TOPIQ'), ('cx', 'ConvNeXt'))},
          'control, TOPIQ trained on KADID-10k: anchored - plain': gain('f5-kadid-public anchored', 'f5-kadid-public plain'),
          'trees, 11 classical metrics: mundlak - usual': gain('trees-classical-mundlak', 'trees-classical-usual'),
          'halves of PIPAL: gain on far - gain on near': {'f8-within-far anchored': 1, 'f8-usual-far plain': -1, 'f8-within-near anchored': -1, 'f8-usual-near plain': 1},
          **{f'{a} - HaarPSI': gain(a, 'HaarPSI') for a in ('f1-tq-within anchored', 'f1-cx-within anchored', 'f1-public anchored', 'trees-full-mundlak')}}


def items(db):
    """Without the ratings."""
    from poolfr import load_db
    its = [{k: i[k] for k in ('dist', 'ref', 'ref_id', 'dtype')} for i in load_db(db)]
    assert (len(its), len({i['ref_id'] for i in its})) == ROWS[db]
    return its


def digest(db):
    h = hashlib.sha256()
    for i in items(db):
        for k in ('dist', 'ref'):
            with open(i[k], 'rb') as f:
                h.update(hashlib.sha256(f.read()).digest())
    return h.hexdigest()


def export():
    import pickle
    out = {}
    for db in DBS:
        with open(os.path.join(T.ROOT, 'results', 'features', f'{db}.pkl'), 'rb') as f:
            d = pickle.load(f)
        at = {F.key(t, n): j for j, (t, n) in enumerate(zip(d['dtype'], d['files']))}
        keys = [F.key(i['dtype'], i['dist']) for i in items(db)]
        assert len(at) == len(keys) == ROWS[db][0]
        out.update({f'{db}_X': d['X'][[at[k] for k in keys]].astype(np.float32), f'{db}_names': np.array(d['names']), f'{db}_keys': np.array(keys)})
    np.savez_compressed(FEAT, **out)
    json.dump({db: digest(db) for db in DBS}, open(DIGEST, 'w'), indent=1)
    print({k: v.shape for k, v in out.items()})


def table(db):
    its = items(db)
    with np.load(FEAT) as z:
        assert z[f'{db}_keys'].tolist() == [F.key(i['dtype'], i['dist']) for i in its]
        return np.nan_to_num(z[f'{db}_X'].astype(float), nan=0.0, posinf=0.0, neginf=0.0), z[f'{db}_names'].tolist(), np.array([i['ref_id'] for i in its])


def images(db):
    assert digest(db) == json.load(open(DIGEST))[db], f'{db}: other images than on the laptop'
    print(f'{db}: IMAGES IDENTICAL')


def nets(db):
    import torch
    import pyiqa
    import poolfr as Z
    from features import load_rgb, to_t
    images(db)
    its, path = items(db), os.path.join(OUT, f'f10_nets_{db}.npz')
    done = dict(np.load(path)) if os.path.exists(path) else {}

    def save(name, q, rr):
        assert np.isfinite(q).all() and np.isfinite(rr).all() and len(q) == len(rr) == len(its)
        done.update({f'{name}|q': q, f'{name}|rr': rr})  # q: plain score s(D, R)
        np.savez(path + '.tmp.npz', **done)
        os.replace(path + '.tmp.npz', path)
        print(db, name, flush=True)
    for tag in NETS:
        if f'{tag}|q' in done:
            continue
        cfg = json.load(open(os.path.join(OUT, tag + '.json')))
        cfg['data'] = [tuple(x) for x in cfg['data']]
        Z.check_names(cfg, [db])
        assert cfg['anchor'] == 0
        m = Z.Model(cfg['bb'], len(cfg['data']), 0).to(Z.DEV)
        m.load_state_dict(torch.load(os.path.join(Z.CKPT, tag + '.pt'), map_location=Z.DEV))
        m.eval()
        if tag in CHECKED:
            q, rr = Z.predict(m.net, [dict(dist=i['dist'], ref=i['ref'], ref_id=i['ref_id']) for i in Z.load_db('csiq')], 0)
            old = T.forms(tag, 'csiq')
            r = srocc(q, old['plain']), srocc(q - rr, old['anchored'])
            print(f'  {tag}: CSIQ scores against the stored ones, SROCC {r[0]:.6f} and {r[1]:.6f}')
            assert min(r) > .9999
        save(tag, *Z.predict(m.net, its, 0))
        del m
        torch.cuda.empty_cache()
    if 'ahiq|q' not in done:  # as in replication.py
        m, s, rr = pyiqa.create_metric('ahiq', device='cuda', as_loss=False), [], {}
        with torch.no_grad():
            for i in its:
                R = to_t(load_rgb(i['ref']))
                if i['ref'] not in rr:
                    rr[i['ref']] = float(m(R, R).item())
                s.append(float(m(to_t(load_rgb(i['dist'])), R).item()))
        save('ahiq', np.array(s), np.array([rr[i['ref']] for i in its]))
    print('NETS DONE', db, len(done) // 2, 'models', flush=True)


def trees():
    X, y, g, names = F.train_rows()
    tg, out = {db: table(db) for db in DBS}, {}
    Xc, nc, gc = F.table('csiq')
    for c, cols in (('full', 'base'), ('classical', 'classical')):
        for form in ('usual', 'mundlak'):
            A, b, tf = F.prepare(X[:, F.columns(names, cols)], y, g, form)
            for s in SEEDS:
                f = F.fit('trees', A, b, s, None, None)
                with np.load(F.SCORES) as z:  # the model of F3 has to come out again
                    r = srocc(f(tf(Xc[:, F.columns(nc, cols)], gc, 'pair')), z[f'trees-{c}-{form}-pair-s{s}_csiq'])
                assert r > .9999, r
                for db in DBS:
                    Xt, nt, gt = tg[db]
                    out[f'trees-{c}-{form}-s{s}_{db}'] = f(tf(Xt[:, F.columns(nt, cols)], gt, 'pair'))
                print(c, form, s, f'CSIQ against F3: SROCC {r:.6f}', flush=True)
    np.savez(TREES, **out)
    print('TREES DONE', len(out), 'score vectors')


def load_scores():
    Q = {}
    for db in DBS:
        with np.load(os.path.join(OUT, f'f10_nets_{db}.npz')) as z:
            for tag in NETS + ['ahiq']:
                arm = tag[:-3] if tag[-3:-1] == '-s' else tag
                for form, v in (('plain', z[f'{tag}|q']), ('anchored', z[f'{tag}|q'] - z[f'{tag}|rr'])):
                    Q.setdefault(f'{arm} {form}', {}).setdefault(db, []).append(v)
        with np.load(TREES) as z:
            for c in ('full', 'classical'):
                for form in ('usual', 'mundlak'):
                    Q.setdefault(f'trees-{c}-{form}', {})[db] = [z[f'trees-{c}-{form}-s{s}_{db}'] for s in SEEDS]
        X, names, _ = table(db)
        for m, f in METRICS.items():
            Q.setdefault(m, {})[db] = [X[:, names.index(f)]]
    return Q


METRICS = {'HaarPSI': 'pix_haarpsi', 'VSI': 'pix_vsi'}


def tests(Q, y, g):
    B, arms = {}, list(Q)
    for k, db in enumerate(DBS):
        cols = {a: Q[a][db] * (len(SEEDS) // len(Q[a][db])) for a in arms}  # single models are repeated, which does not change their mean
        B[db] = D.boot(cols, arms, y[db], g[db], [0, k])

    def one(c):
        assert set(c) <= set(arms), set(c) - set(arms)
        w = np.array([c.get(a, 0) for a in arms], float)
        d = np.mean([B[n][1] @ w for n in DBS], 0)
        return dict(diff=float(np.mean([B[n][0] @ w for n in DBS])), ci95=P.ci(d), p=float(min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (T.DRAWS + 1))),
                    per_db={n: dict(diff=float(B[n][0] @ w), ci95=P.ci(B[n][1] @ w)) for n in DBS})
    prim = {k: one(c) for k, c in PRIMARY.items()}
    for k, p in zip(prim, T.holm([t['p'] for t in prim.values()])):
        prim[k].update(p_holm=p, passed=bool(p < .05 and prim[k]['diff'] > 0 and min(v['diff'] for v in prim[k]['per_db'].values()) >= -.005))
    return prim, {k: one(c) for k, c in SECOND.items()}, {a: {n: float(B[n][0][i]) for n in DBS} for i, a in enumerate(arms)}


def score():
    assert not os.path.exists(TESTS), f'{TESTS} exists: scored once'
    Q = load_scores()  # fails here if anything is missing; no rating has been used
    with open(os.path.join(OUT, 'scorings.log'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} reserve F10 vclfer,livem final\n')
    y, g = {n: F.ratings(n) for n in DBS}, {n: table(n)[2] for n in DBS}
    prim, sec, tab = tests(Q, y, g)
    share = {n: P.share(y[n], g[n]) for n in DBS}
    json.dump(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), draws=T.DRAWS, seeds=SEEDS, rating_share=share, primary=prim, secondary=sec, srocc=tab), open(TESTS, 'w'), indent=1)
    print('between-pool share of the ratings', share)
    for a, v in tab.items():
        print(f'{a:28s}', ' '.join(f'{n} {x:.4f}' for n, x in v.items()), f'mean {np.mean(list(v.values())):.4f}')
    for k, t in {**prim, **sec}.items():
        print(k, json.dumps(t))
    print('SCORE DONE')


def selftest():
    T.DRAWS = 300  # the smallest p is 2 / 301, times 5 below .05
    rng, g = np.random.default_rng(0), {'vclfer': np.repeat(np.arange(23), 24), 'livem': np.repeat(np.arange(14), 30)}
    y = {n: rng.normal(size=len(g[n])) for n in DBS}
    arms = {a for c in {**PRIMARY, **SECOND}.values() for a in c}
    good = {c for t in PRIMARY.values() for c, s in t.items() if s > 0}
    single = lambda a: a.startswith(('f1-public', 'f5', 'ahiq', 'Haar'))
    Q = {a: {n: [y[n] + (.3 if a in good else .9) * rng.normal(size=len(y[n])) for _ in range(1 if single(a) else 3)] for n in DBS} for a in arms}
    prim, sec, tab = tests(Q, y, g)
    assert all(t['passed'] for t in prim.values()), prim
    assert abs(tab['HaarPSI']['livem'] - srocc(Q['HaarPSI']['livem'][0], y['livem'])) < 1e-12 and len(sec) == 11
    print('SELFTEST PASSED')


if __name__ == '__main__':
    what, arg = (sys.argv + ['', ''])[1:3]
    if what in ('images', 'nets') and arg in DBS:
        dict(images=images, nets=nets)[what](arg)
    elif what in ('export', 'trees', 'score', 'selftest') and not arg:
        dict(export=export, trees=trees, score=score, selftest=selftest)[what]()
    else:
        raise SystemExit(__doc__)
