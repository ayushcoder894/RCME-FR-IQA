"""Test F9: does the network design cost accuracy when there are few training photographs? (protocol: results/exp/design_freeze.md, 2027-01-02)

python photos.py rows       3,000 images of KADID-10k from 25 or from 75 references -> f9_rows.npz (no rating)
python photos.py score      scores everything once -> f9_tests.json
python photos.py selftest   made-up numbers
The networks (f9-*) come from poolfr.py, started by code/server/run_f9.sh."""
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
import halves as H
from final_tests import OUT, SEEDS

ROWS, TESTS = os.path.join(OUT, 'f9_rows.npz'), os.path.join(OUT, 'f9_tests.json')
SETS = {'n25': (25, 24), 'n75': (75, 8)}  # references, images of each of the five distortion levels per reference
H.PRIMARY = {'N1': {**H.gain('n75'), **H.gain('n25', s=-1)}, 'N2': H.gain('n25', s=-1)}
H.SECOND = {'n25: complete design - usual': H.gain('n25'), 'n75: complete design - usual': H.gain('n75'),
            **{f'{h}: anchored - plain, usual loss': H.gain(h, 'usual anchored') for h in SETS},
            **{f'{h}: loss alone, both anchored': H.gain(h, 'within', 'usual anchored') for h in SETS}}


def rows():
    from poolfr import load_db
    its = load_db('kadid10k')
    lev = np.array([int(os.path.splitext(os.path.basename(i['dist']))[0].split('_')[2]) for i in its])
    g, out = np.array([i['ref_id'] for i in its]), {}
    X, names, _ = F.table('kadid10k')
    C = X[:, F.columns(names, 'classical')]
    for name, (refs, per) in SETS.items():
        for s in SEEDS:
            r = np.random.default_rng([9, s, refs])
            k = np.zeros(len(g), bool)
            for u in r.choice(np.unique(g), refs, replace=False):
                for l in range(1, 6):
                    k[r.choice(np.where((g == u) & (lev == l))[0], per, replace=False)] = True
            assert k.sum() == 3000 and len(np.unique(g[k])) == refs
            out[f'{name}-s{s}'] = k
            print(name, s, 'median share of the classical metrics between the pools', round(float(np.median([P.share(c, g[k]) for c in C[k].T])), 3))
    np.savez_compressed(ROWS, **out)


def score():
    assert not os.path.exists(TESTS), f'{TESTS} exists: scored once'
    Q = {}
    for l, main in H.FORM.items():
        for h in SETS:
            for n in D.NEW:
                f = [T.forms(f'f9-{l}-{h}-s{s}', n) for s in SEEDS]
                for form in ('plain', 'anchored'):
                    Q.setdefault(f'{l}-{h}' if form == main else f'{l} {form}-{h}', {})[n] = [v[form] for v in f]
    with open(os.path.join(OUT, 'scorings.log'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} photos F9 live,csiq,tid2013 final\n')
    prim, sec, tab = H.tests(Q, {n: F.ratings(n) for n in D.NEW}, {n: F.table(n)[2] for n in D.NEW})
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
    Q = {f'{a}-{h}': {n: [y[n] + (1. if (a, h) == ('within', 'n25') else .4) * rng.normal(size=750) for _ in SEEDS] for n in D.NEW}
         for a in ('usual', 'usual anchored', 'within', 'within plain') for h in SETS}
    prim, sec, _ = H.tests(Q, y, g)
    assert all(t['confirmed'] for t in prim.values()) and len(sec) == 6 and sec['n25: complete design - usual']['diff'] < -.05
    print('SELFTEST PASSED')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) == 2 else ''
    if what not in ('rows', 'score', 'selftest'):
        raise SystemExit(__doc__)
    dict(rows=rows, score=score, selftest=selftest)[what]()
