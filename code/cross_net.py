"""Cross-database heads trained on KADID-10k only: python cross_net.py tab | tabpfn | net [epochs crop freeze] | combine [--final]

tab    : the 17 tabular RCME heads, fitted exactly as in run_exp.py cross (same seed and inner folds).
tabpfn : TabPFN with KADID-10k rows as context (base groups); out-of-fold predictions on three reference-disjoint KADID-10k folds
         and predictions for LIVE, CSIQ and TID2013 with all KADID-10k rows as context.
net    : TOPIQ-FR initialised from PIPAL, one network per KADID-10k fold; the targets get the mean of the three networks.
combine: equal-weight mean of the standardised heads named on the command line (final model: tabpfn tabicl net-e6-c320-f2 fr-cnxt-e6-c320
         fr-dinos-e6-c320; the last two are written by fr_nets.py, tabicl by tabicl_head.py cross). Equal weights are fixed in advance: weights
         fitted on KADID-10k would favour heads that fit this database best, which is not what transfers. Standardisation uses
         KADID-10k out-of-fold statistics only. Target labels are read only with --final.
Output: results/exp/cross_heads/<head>.npz"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.model_selection import GroupKFold
from run_exp import load, metrics, OUT

BASE = 'pix+dfr+nr+clip+dino+col+err'.split('+')
TG = ('live', 'csiq', 'tid2013')
D = os.path.join(OUT, 'cross_heads')
os.makedirs(D, exist_ok=True)

if __name__ == '__main__':
    mode = sys.argv[1]
    src = load('kadid10k')
    y, g = src['y'], src['groups']
    F = list(GroupKFold(3).split(y, groups=g))
    if mode == 'tabpfn':
        from model import select
        from tabpfn_head import fit_predict
        c, _ = select(src, BASE)
        o = dict(oof=np.zeros(len(y)))
        for a, b in F:
            o['oof'][b] = fit_predict(src['X'][a][:, c], y[a], src['X'][b][:, c], 0)
        for t in TG:
            d = load(t)
            ct, _ = select(d, BASE)
            assert [d['names'][i] for i in ct] == [src['names'][i] for i in c]
            o[t] = fit_predict(src['X'][:, c], y, d['X'][:, ct], 0)
        np.savez(os.path.join(D, 'tabpfn.npz'), **o)
        m = [metrics(o['oof'][b], y[b], mapped=True) for _, b in F]
    elif mode == 'net':
        from datasets import LOADERS
        import net_head as N
        ep, size, fr = (int(x) for x in (sys.argv[2:5] or (6, 320, 2)))
        path, P = os.path.join(D, f'net-e{ep}-c{size}-f{fr}.npz'), N.Pairs(LOADERS['kadid10k']())
        o = dict(np.load(path)) if os.path.exists(path) else dict(oof=np.full(len(y), np.nan))
        for k, (a, b) in enumerate(F):
            if f'live{k}' in o:
                continue
            pack = N.train(P, y, a, 'pipal', ep, size, 900 + k, fr)
            o['oof'][b] = N.predict(pack, P, b)
            for t in TG:
                it = LOADERS[t]()
                o[f'{t}{k}'] = N.predict(pack, N.Pairs(it), np.arange(len(it)))
            np.savez(path, **o)
        for t in TG:
            o[t] = np.mean([o[f'{t}{k}'] for k in range(3)], 0)
        np.savez(path, **o)
        m = [metrics(o['oof'][b], y[b], mapped=True) for _, b in F]
    elif mode == 'tab':
        from model import RCME
        r = RCME(seed=0).fit(src, np.arange(len(y)))
        o = dict(oof=r.oof, w=r.w, names=np.array(r.l1['names']))
        for t in TG:
            d = load(t)
            assert [d['names'][c] for c in r.cols] == [src['names'][c] for c in r.cols]
            o[t] = r.predict(d, np.arange(len(d['y'])), return_heads=True)[1]
        np.savez(os.path.join(D, 'tab.npz'), **o)
        m = [metrics(((r.oof - r.oof.mean(0)) / r.oof.std(0) @ r.w)[b], y[b], mapped=True) for _, b in F]
    else:
        heads = [a for a in sys.argv[2:] if not a.startswith('--')]
        Q = {h: np.load(os.path.join(D, f'{h}.npz')) for h in heads}

        def z(v, ref):
            return (v - ref.mean(0)) / ref.std(0)

        def fused(key, names):  # equal weights; the tabular heads first form one equal-weight head of their own
            out = []
            for h in names:
                v, ref = Q[h][key], Q[h]['oof']
                if ref.ndim == 2:
                    v, ref = z(v, ref).mean(1), z(ref, ref).mean(1)
                out.append(z(v, ref))
            return np.mean(out, 0)
        m = [metrics(fused('oof', heads)[b], y[b], mapped=True) for _, b in F]
        for h in heads:
            q = [metrics(fused('oof', [h])[b], y[b], mapped=True) for _, b in F]
            print(f'  {h}: {np.mean([v["srocc"] for v in q]):.4f}/{np.mean([v["plcc"] for v in q]):.4f}')
        if '--final' in sys.argv:
            res = {}
            for t in TG:
                yt = load(t)['y']
                res[t] = metrics(fused(t, heads), yt, mapped=True)
                res[t]['heads'] = {h: metrics(fused(t, [h]), yt, mapped=True) for h in heads}
                print(f'  TEST kadid10k->{t}: {res[t]["srocc"]:.4f}/{res[t]["plcc"]:.4f}')
            json.dump(dict(heads=heads, targets=res), open(os.path.join(OUT, 'crossnet_kadid10k.json'), 'w'), indent=1)
    print(f'{mode}: KADID-10k inner-fold SROCC {np.mean([q["srocc"] for q in m]):.4f} PLCC {np.mean([q["plcc"] for q in m]):.4f}', flush=True)
