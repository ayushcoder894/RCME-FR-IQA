"""Experiment runner.
python run_exp.py intra   <dataset> [n_splits]
python run_exp.py cross   <train_dataset> <test1,test2,...>
python run_exp.py zeroshot <dataset>
Ablations: abl_feat.py (feature groups) and refuse.py (fusion rules and heads).
"""
import os
import sys
import json
import time
import pickle
import warnings
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import spearmanr, pearsonr, kendalltau

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
from model import RCME, GROUPS

ROOT = os.environ.get('RCME_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
FEAT = os.environ.get('RCME_FEATURES', os.path.join(ROOT, 'results', 'features'))
SEED0 = int(os.environ.get('RCME_SEED0', 0))  # first split seed; another value gives fresh splits with their own output folder
OUT = os.path.join(ROOT, 'results', 'exp', *([f'seeds{SEED0}'] if SEED0 else []))
TAG = os.environ.get('EXP_TAG', '')  # suffix for output files
os.makedirs(os.path.join(OUT, 'preds'), exist_ok=True)
SAVE_TAG = 'run'
os.makedirs(OUT, exist_ok=True)


def load(name):
    d = pickle.load(open(os.path.join(FEAT, f'{name}.pkl'), 'rb'))
    for suf in ('extra', 'err'):
        ep = os.path.join(FEAT, f'{name}_{suf}.pkl')
        if os.path.exists(ep) and os.environ.get('USE_EXTRA', '1') == '1':
            e = pickle.load(open(ep, 'rb'))
            assert e['files'] == d['files'], f'{suf} features are not row-aligned'
            d['X'] = np.hstack([d['X'], e['X']])
            d['names'] = list(d['names']) + list(e['names'])
            d['dense'].update(e['dense'])
        elif os.environ.get('USE_EXTRA', '1') == '1':
            raise FileNotFoundError(f'{ep} is missing: run extract_{suf}.py first (USE_EXTRA=0 runs without it)')
    for suf in ('more', 'vis'):  # optional groups (mor, kad, vis): used only by experiments that name them
        ep = os.path.join(FEAT, f'{name}_{suf}.pkl')
        if os.path.exists(ep) and os.environ.get('USE_EXTRA', '1') == '1':
            e = pickle.load(open(ep, 'rb'))
            assert e['files'] == d['files'], f'{suf} features are not row-aligned'
            d['X'] = np.hstack([d['X'], e['X']])
            d['names'] = list(d['names']) + list(e['names'])
            d['dense'].update(e['dense'])
    d['X'] = np.nan_to_num(d['X'], nan=0.0, posinf=0.0, neginf=0.0)
    for k in d['dense']:
        d['dense'][k] = np.nan_to_num(d['dense'][k].astype(np.float64))
    return d


def logistic4(x, b1, b2, b3, b4):
    return (b1 - b2) / (1 + np.exp(-(x - b3) / (np.abs(b4) + 1e-8))) + b2


def plcc_mapped(p, y):
    try:
        p0 = [y.max(), y.min(), np.mean(p), np.std(p) + 1e-6]
        popt, _ = curve_fit(logistic4, p, y, p0=p0, maxfev=20000)
        return pearsonr(logistic4(p, *popt), y)[0]
    except Exception:
        return abs(pearsonr(p, y)[0])


def metrics(p, y, mapped=False):
    s = spearmanr(p, y)[0]
    pl = plcc_mapped(p, y) if mapped else pearsonr(p, y)[0]
    return dict(srocc=float(s), plcc=float(pl), krocc=float(kendalltau(p, y)[0]))


def splits(data, n, seed0=SEED0, frac=0.8):
    ug = np.unique(data['groups'])
    out = []
    for s in range(n):
        rng = np.random.RandomState(seed0 + s)
        tr_g = set(rng.choice(ug, int(round(frac * len(ug))), replace=False))
        tr = np.array([g in tr_g for g in data['groups']])
        out.append((np.where(tr)[0], np.where(~tr)[0]))
    return out


def run_config(data, sp, cfg, with_heads=False):
    res = []
    for i, (tr, te) in enumerate(sp):
        t = time.time()
        m = RCME(seed=i, **cfg).fit(data, tr)
        p, P = m.predict(data, te, return_heads=True)
        r = metrics(p, data['y'][te], mapped=True)
        r['time'] = time.time() - t
        r['weights'] = dict(zip(m.l1['names'], np.round(m.w, 4).tolist()))
        if with_heads:
            r['heads'] = {n: metrics(P[:, j], data['y'][te], mapped=True) for j, n in enumerate(m.l1['names'])}
            if getattr(m, 'oof', None) is not None:  # keep everything needed to re-score other fusion rules offline
                np.savez(os.path.join(OUT, 'preds', f'{SAVE_TAG}_s{i}.npz'), oof=m.oof, P=P, ytr=m.oof_y, gtr=m.oof_g,
                         yte=data['y'][te], te=te, names=np.array(m.l1['names']))
            r['pred'] = np.round(p, 5).tolist()
            r['test_idx'] = te.tolist()
        res.append(r)
        print(f'    split {i}: SROCC {r["srocc"]:.4f} PLCC {r["plcc"]:.4f} ({r["time"]:.0f}s)', flush=True)
    return res


def summary(res):
    s = np.array([r['srocc'] for r in res]); p = np.array([r['plcc'] for r in res])
    return dict(srocc_med=float(np.median(s)), plcc_med=float(np.median(p)), srocc_mean=float(s.mean()),
                plcc_mean=float(p.mean()), srocc_std=float(s.std()), plcc_std=float(p.std()), n=len(res))


def main():
    exp = sys.argv[1]
    if exp == 'intra':
        name, n = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10
        data = load(name)
        global SAVE_TAG
        SAVE_TAG = f'intra_{name}{TAG}'
        print(f'[intra] {name} X={data["X"].shape}', flush=True)
        res = run_config(data, splits(data, n), {}, with_heads=True)
        json.dump(dict(summary=summary(res), splits=res), open(os.path.join(OUT, f'intra_{name}{TAG}.json'), 'w'), indent=1)
        print('SUMMARY', summary(res), flush=True)
    elif exp == 'cross':
        src, tgts = sys.argv[2], sys.argv[3].split(',')
        groups = tuple(sys.argv[4].split('+')) if len(sys.argv) > 4 else GROUPS
        gtag = '' if len(sys.argv) <= 4 else '_' + sys.argv[4].replace('+', '-')
        data = load(src)
        t = time.time()
        m = RCME(seed=0, groups=groups).fit(data, np.arange(len(data['y'])))
        print(f'[cross] trained on {src} in {time.time() - t:.0f}s, weights {np.round(m.w, 3)}', flush=True)
        out = {}
        for tg in tgts:
            dt = load(tg)
            assert [dt['names'][c] for c in m.cols] == [data['names'][c] for c in m.cols]  # optional groups may exist for one database only
            p, P = m.predict(dt, np.arange(len(dt['y'])), return_heads=True)
            out[tg] = metrics(p, dt['y'], mapped=True)
            out[tg]['heads'] = {n: metrics(P[:, j], dt['y'], mapped=True) for j, n in enumerate(m.l1['names'])}
            print(f'  {src}->{tg}: {out[tg]["srocc"]:.4f} / {out[tg]["plcc"]:.4f}', flush=True)
            np.savez(os.path.join(OUT, 'preds', f'cross_{src}{TAG}{gtag}_{tg}.npz'), pred=p, P=P, names=np.array(m.l1['names']), y=dt['y'])
        json.dump(out, open(os.path.join(OUT, f'cross_{src}{TAG}{gtag}.json'), 'w'), indent=1)
    elif exp == 'zeroshot':
        name = sys.argv[2]
        data = load(name)
        out = {}
        for j, n in enumerate(data['names']):
            x = data['X'][:, j]
            if np.std(x) < 1e-12:
                continue
            s = spearmanr(x, data['y'])[0]
            out[n] = dict(srocc=float(abs(s)), plcc=float(plcc_mapped(np.sign(s) * x, data['y'])))
        json.dump(out, open(os.path.join(OUT, f'zeroshot_{name}{TAG}.json'), 'w'), indent=1)
        for n, r in sorted(out.items(), key=lambda kv: -kv[1]['srocc'])[:15]:
            print(f'  {n:28s} {r["srocc"]:.4f} {r["plcc"]:.4f}')
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
