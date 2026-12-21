"""TabPFN head for the RCME ensemble: python tabpfn_head.py <db> <split,split,...|all> <group+group+...> [--inner-only] [--train60] [--meta] [--est=8]

TabPFN v2 (Hollmann et al., Nature 2025) is a transformer pre-trained on synthetic tables; it is used frozen, with the training
rows as context. The protocol equals that of the other heads: out-of-fold predictions on the three reference-disjoint inner folds,
then predictions of the test rows with all training rows as context. Same output format as net_head.py:
results/exp/preds_net/<db>_tabpfn-<groups>_s<i>.npz.
The extra group name xf adds transfer features: predictions of the heads trained on KADID-10k only (cross_net.py tab and tabpfn).
It is not available for KADID-10k itself.
--train60 trains on 60 % of the references, the same ones as intra60.py (tag suffix -t60). --meta appends the out-of-fold ridge meta-features
of the dense blocks (suffix -m), fitted on the context rows only. --emb=<network tag,...> appends, for every network of fr_nets.py, its score
and the first --pca=8 principal components of its embedding; the components are fitted on the context rows only (suffix -emb<networks>p<pca>;
not available for KADID-10k, whose labels the networks have seen). --est sets the ensemble size (suffix -e<n>). Needs tabpfn==2.1.0 (installed in a separate environment)."""
import os
import sys
import time
import numpy as np

os.environ.setdefault('TABPFN_DISABLE_TELEMETRY', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from run_exp import load, splits, metrics, OUT
from model import select, meta_features, meta_apply
from intra60 import train60
from cooldown import cooldown

NAMES = {'pix+dfr+nr+clip+dino+col+err': 'base', 'pix+dfr+nr+clip+dino+col+err+vis': 'vis', 'pix+dfr+nr+clip+dino+col+err+kad': 'kad',
         'pix+dfr+nr+clip+dino+col+err+kad+vis': 'kadvis',
         'pix+dfr+nr+clip+dino+col+err+kad+xf': 'kadxf', 'pix+dfr+nr+clip+dino+col+err+xf': 'xf'}


MAX_ROWS = 3000  # larger training sets do not fit on 8 GB: every ensemble member then sees its own random SUB rows
SUB, N_SUB = 2500, 16


def fit_predict(Xa, ya, Xb, seed, n_est=8):
    import torch
    from tabpfn import TabPFNRegressor
    torch.cuda.set_per_process_memory_fraction(0.75)  # leave memory for the desktop
    big = len(Xa) > MAX_ROWS
    m = TabPFNRegressor(n_estimators=N_SUB if big else n_est, device='cuda', random_state=seed, ignore_pretraining_limits=True, n_jobs=2,
                        fit_mode='low_memory' if big else 'fit_preprocessors', inference_config=dict(SUBSAMPLE_SAMPLES=SUB) if big else None)
    cooldown()
    m.fit(Xa, ya)
    p = []
    for i in range(0, len(Xb), 1000):
        cooldown()
        p.append(m.predict(Xb[i:i + 1000]))
    p = np.concatenate(p)
    torch.cuda.empty_cache()
    return p


def transfer(db):
    """KADID-10k-trained predictions for another database, in units of the KADID-10k out-of-fold predictions."""
    assert db != 'kadid10k', 'transfer features would leak the labels of KADID-10k'
    out = []
    for h in ('tab', 'tabpfn'):
        q = np.load(os.path.join(OUT, 'cross_heads', f'{h}.npz'))
        ref, v = q['oof'].reshape(len(q['oof']), -1), q[db].reshape(len(q[db]), -1)
        out.append((v - ref.mean(0)) / ref.std(0))
    return np.hstack(out)


if __name__ == '__main__':
    inner_only, t60 = '--inner-only' in sys.argv, '--train60' in sys.argv
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    meta, est = '--meta' in sys.argv, next((int(x[6:]) for x in sys.argv if x.startswith('--est=')), 8)
    db, which, groups = a[0], a[1], a[2].split('+')
    data = load(db)
    cols, dense = select(data, groups)
    assert {data['names'][c].split('_')[0] for c in cols} == set(groups) - {'xf'}, 'a feature group is missing'
    X, y, g = data['X'][:, cols], data['y'], data['groups']
    if 'xf' in groups:
        X = np.hstack([X, transfer(db)])
    opt, H = dict(x[2:].split('=') for x in sys.argv if x.startswith('--') and '=' in x), []
    pca = int(opt.get('pca', 8))
    if 'emb' in opt:
        from emb_head import networks
        assert db != 'kadid10k', 'the networks have seen KADID-10k labels'
        H = networks(db, opt['emb'].split(','))  # one matrix per network, last column = score

    def run(ctx, q, s):
        A, B = X[ctx], X[q]
        for k in dense if meta else []:
            oof, pack = meta_features(data['dense'][k][ctx], y[ctx], g[ctx])
            A, B = np.column_stack([A, oof]), np.column_stack([B, meta_apply(pack, data['dense'][k][q])])
        for h in H:
            P = PCA(pca, random_state=0).fit(h[ctx, :-1])
            A, B = np.column_stack([A, P.transform(h[ctx, :-1]), h[ctx, -1]]), np.column_stack([B, P.transform(h[q, :-1]), h[q, -1]])
        return fit_predict(A, y[ctx], B, s, est)

    tag = 'tabpfn-' + NAMES.get('+'.join(groups), '-'.join(groups)) + ('-m' if meta else '') + (f'-emb{len(H)}p{pca}' if H else '') + (f'-e{est}' if est != 8 else '') + ('-t60' if t60 else '')
    os.makedirs(os.path.join(OUT, 'preds_net'), exist_ok=True)
    for s, (tr, te) in enumerate(splits(data, 10)):
        if which != 'all' and s not in [int(x) for x in which.split(',')]:
            continue
        if t60:
            tr = train60(tr, g, s)[0]
        path, t = os.path.join(OUT, 'preds_net', f'{db}_{tag}_s{s}.npz'), time.time()
        st = dict(np.load(path)) if os.path.exists(path) else dict(oof=np.full(len(tr), np.nan), pte=np.full(len(te), np.nan), tr=tr, te=te)
        F = [(p, q) for p, q in GroupKFold(3).split(tr, groups=g[tr])]
        for p, q in F:
            if np.isnan(st['oof'][q]).any():
                st['oof'][q] = run(tr[p], tr[q], s)
        if not inner_only and np.isnan(st['pte']).any():
            st['pte'] = run(tr, te, s)  # test labels are not used or scored here
        np.savez(path, **st)
        m = [metrics(st['oof'][q], y[tr[q]], mapped=True) for _, q in F]
        print(f'{db} {tag} split {s}: inner-fold SROCC {np.mean([r["srocc"] for r in m]):.4f} PLCC {np.mean([r["plcc"] for r in m]):.4f} ({time.time() - t:.0f}s)', flush=True)
    print('TABPFN HEAD FINISHED', flush=True)
