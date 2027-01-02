"""Final test F12 on two databases never used before, CID22 (validation set) and CID:IQ (protocol: results/exp/design_freeze.md, 2027-01-02).

python fresh.py nets <db>     (GPU) all networks trained on PIPAL from their stored weights, and HaarPSI -> f12_nets_<db>.npz; no rating is used
python fresh.py score         scores everything once -> f12_tests.json
python fresh.py selftest      made-up numbers
<db>: cid22 or cidiq. The bootstrap and the rules are those of F10 (reserve.py)."""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_tests as T
import reserve as R
import pool_effect as P
from final_tests import OUT, SEEDS, srocc

NEW, OLD = ('cid22', 'cidiq'), ('vclfer', 'livem')
ROWS = {'cid22': (4292, 49), 'cidiq': (690, 23)}
TESTS = os.path.join(OUT, 'f12_tests.json')
NAMES = {'tq': 'TOPIQ', 'cx': 'ConvNeXt'}
F1 = [f'f1-{b}-{l}-s{s}' for b in NAMES for l in ('usual', 'within') for s in SEEDS] + ['f1-public', 'f5-kadid-public']  # also scored in F10
NETS = F1 + [f'f11-{b}-{l}-s{s}' for b in NAMES for l in ('rank', 'offset') for s in SEEDS]
CHECKED = ('f1-tq-usual-s1', 'f1-cx-usual-s1', 'f11-tq-rank-s1', 'f11-cx-offset-s1', 'f1-public')  # their stored CSIQ scores have to come out again
gain = R.gain
PRIMARY = {'U1': gain('f1-tq-usual anchored', 'f1-tq-usual plain'), 'U2': gain('f1-cx-usual anchored', 'f1-cx-usual plain'),
           'U3': gain('f1-public anchored', 'f1-public plain'),
           'U4': gain('f1-tq-within anchored', 'f1-tq-usual plain'), 'U5': gain('f1-cx-within anchored', 'f1-cx-usual plain')}
OLD_SECOND = {'AHIQ: anchored - plain': gain('ahiq anchored', 'ahiq plain'),
              'control, TOPIQ trained on KADID-10k: anchored - plain': gain('f5-kadid-public anchored', 'f5-kadid-public plain'),
              **{f'{n}: loss alone, both anchored': gain(f'f1-{b}-within anchored', f'f1-{b}-usual anchored') for b, n in NAMES.items()},
              **{f'{a} - HaarPSI': gain(a, 'HaarPSI') for a in ('f1-tq-within anchored', 'f1-cx-within anchored', 'f1-public anchored')}}
SECOND = {**OLD_SECOND, **{f'{n}, {l}: anchored - plain': gain(f'f11-{b}-{l} anchored', f'f11-{b}-{l} plain') for b, n in NAMES.items() for l in ('rank', 'offset')}}


def items(db):
    """Without the ratings."""
    from poolfr import load_db
    its = [{k: i[k] for k in ('dist', 'ref', 'ref_id')} for i in load_db(db)]
    assert (len(its), len({i['ref_id'] for i in its})) == ROWS[db], (len(its), len({i['ref_id'] for i in its}))
    return its


def nets(db):
    import torch
    import piq
    import pyiqa
    import poolfr as Z
    from features import load_rgb, to_t
    its, path = items(db), os.path.join(OUT, f'f12_nets_{db}.npz')
    done = dict(np.load(path)) if os.path.exists(path) else {}

    def save(name, q, rr):
        q, rr = np.asarray(q, float), np.asarray(rr, float)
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
    with torch.no_grad():
        if 'ahiq|q' not in done:  # as in replication.py
            m, s, rr = pyiqa.create_metric('ahiq', device='cuda', as_loss=False), [], {}
            for i in its:
                ref = to_t(load_rgb(i['ref']))
                if i['ref'] not in rr:
                    rr[i['ref']] = float(m(ref, ref).item())
                s.append(float(m(to_t(load_rgb(i['dist'])), ref).item()))
            save('ahiq', s, [rr[i['ref']] for i in its])
        if 'HaarPSI|q' not in done:  # as in features.py
            save('HaarPSI', [float(piq.haarpsi(to_t(load_rgb(i['dist'])), to_t(load_rgb(i['ref'])), data_range=1.0).item()) for i in its], np.zeros(len(its)))
    assert set(done) == {f'{t}|{k}' for t in NETS + ['ahiq', 'HaarPSI'] for k in ('q', 'rr')}
    print('NETS DONE', db, len(done) // 2, 'models', flush=True)


def arms_of(files, tags):
    Q = {}
    for db, f in files.items():
        with np.load(os.path.join(OUT, f)) as z:
            for tag in tags:
                arm = tag[:-3] if tag[-3:-1] == '-s' else tag
                for form, v in (('plain', z[f'{tag}|q']), ('anchored', z[f'{tag}|q'] - z[f'{tag}|rr'])):
                    Q.setdefault(f'{arm} {form}', {}).setdefault(db, []).append(v)
    return Q


def run(Q, y, g, dbs, second):
    R.DBS, R.PRIMARY, R.SECOND = dbs, PRIMARY, second
    return R.tests(Q, y, g)


def score():
    import feature_model as F
    assert not os.path.exists(TESTS), f'{TESTS} exists: scored once'
    new = {db: f'f12_nets_{db}.npz' for db in NEW}
    Q = arms_of(new, NETS + ['ahiq'])
    for db, f in new.items():
        with np.load(os.path.join(OUT, f)) as z:
            Q.setdefault('HaarPSI', {})[db] = [z['HaarPSI|q']]
    four = arms_of({**new, **{db: f'f10_nets_{db}.npz' for db in OLD}}, F1 + ['ahiq'])  # fails here if anything is missing; no rating has been used
    four['HaarPSI'] = dict(Q['HaarPSI'])
    for db in OLD:
        X, names, _ = R.table(db)
        four['HaarPSI'][db] = [X[:, names.index('pix_haarpsi')]]
    with open(os.path.join(OUT, 'scorings.log'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} fresh F12 cid22,cidiq final\n')
    y = {n: F.ratings(n) for n in NEW + OLD}
    g = {n: np.array([i['ref_id'] for i in (items(n) if n in NEW else R.items(n))]) for n in NEW + OLD}
    prim, sec, tab = run(Q, y, g, NEW, SECOND)
    allp, alls, _ = run(four, y, g, NEW + OLD, OLD_SECOND)
    share = {n: P.share(y[n], g[n]) for n in NEW}
    json.dump(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), draws=T.DRAWS, seeds=SEEDS, rating_share=share, primary=prim, secondary=sec, srocc=tab,
                   with_f10=dict(note='mean of the four databases of F10 and F12; summary, not a test', **{'rows': {**allp, **alls}})), open(TESTS, 'w'), indent=1)
    print('between-pool share of the ratings', share)
    for a, v in tab.items():
        print(f'{a:28s}', ' '.join(f'{n} {x:.4f}' for n, x in v.items()), f'mean {np.mean(list(v.values())):.4f}')
    for k, t in {**prim, **sec, **{f'F10 and F12 together, {k}': v for k, v in {**allp, **alls}.items()}}.items():
        print(k, json.dumps(t))
    print('SCORE DONE')


def selftest():
    T.DRAWS = 300  # the smallest p is 2 / 301, times 5 below .05
    rng, g = np.random.default_rng(0), {'cid22': np.repeat(np.arange(49), 20), 'cidiq': np.repeat(np.arange(23), 30)}
    y = {n: rng.normal(size=len(g[n])) for n in NEW}
    arms = {a for c in {**PRIMARY, **SECOND}.values() for a in c}
    good = {c for t in PRIMARY.values() for c, s in t.items() if s > 0}
    single = lambda a: a.startswith(('f1-public', 'f5', 'ahiq', 'Haar'))
    Q = {a: {n: [y[n] + (.3 if a in good else .9) * rng.normal(size=len(y[n])) for _ in range(1 if single(a) else 3)] for n in NEW} for a in arms}
    prim, sec, tab = run(Q, y, g, NEW, SECOND)
    assert list(prim) == ['U1', 'U2', 'U3', 'U4', 'U5'] and all(t['passed'] for t in prim.values()) and len(sec) == 11, (prim, len(sec))
    assert abs(tab['HaarPSI']['cidiq'] - srocc(Q['HaarPSI']['cidiq'][0], y['cidiq'])) < 1e-12 and len(NETS) == 26
    print('SELFTEST PASSED')


if __name__ == '__main__':
    what, arg = (sys.argv + ['', ''])[1:3]
    if what == 'nets' and arg in NEW:
        nets(arg)
    elif what in ('score', 'selftest') and not arg:
        dict(score=score, selftest=selftest)[what]()
    else:
        raise SystemExit(__doc__)
