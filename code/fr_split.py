"""Full-reference networks trained inside every split: python fr_split.py <db> <split,...|all> <backbone> [epochs=6] [crop=320] [--inner-only] [--folds=0,1,2]

For every outer split, one network of fr_nets.py (ImageNet initialisation, no auxiliary IQA data) is trained on each of the three
reference-disjoint inner folds that all other heads use. Its scores of the held-out fold form the out-of-fold column. The test images get
the mean of the three networks; none of them has seen a test reference. Scores are averaged over the image and its mirror image. The number of
epochs is fixed and averaged weights are used, nothing is selected on held-out images, and test labels are never passed to any function.
Output: results/exp/preds_net/<db>_fs-<backbone>-e<epochs>-c<crop>_s<i>.npz (same format as net_head.py). Resumes per network."""
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.model_selection import GroupKFold
from datasets import LOADERS
from run_exp import load, splits, metrics, OUT
import net_head as N
import fr_nets as M
from cooldown import cooldown


@torch.no_grad()
def predict(pack, pairs, idx, bs=6):
    """Full-image scores, mean of the image and its mirror image. Consecutive images of equal size are scored together."""
    net, mu, sd = pack
    net.eval()
    out, k = [], 0
    while k < len(idx):
        got = list(pairs.pool.map(pairs.get, idx[k:k + bs]))
        n = 1
        while n < len(got) and got[n][0].shape == got[0][0].shape:
            n += 1
        d, r = N.to_gpu([x[0] for x in got[:n]]), N.to_gpu([x[1] for x in got[:n]])
        with torch.autocast(N.DEV, dtype=torch.bfloat16):
            s = net(d, r).float() + net(d.flip(-1), r.flip(-1)).float()
        out.append(s / 2)
        k += n
        if k % 300 < n:
            cooldown()
    return torch.cat(out).cpu().numpy() * sd + mu


if __name__ == '__main__':
    inner_only = '--inner-only' in sys.argv
    only = [int(x) for x in next((x[8:] for x in sys.argv if x.startswith('--folds=')), '0,1,2').split(',')]
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    db, which, name = a[0], a[1], a[2]
    epochs, size = int(a[3]) if len(a) > 3 else 6, int(a[4]) if len(a) > 4 else 320
    torch.cuda.set_per_process_memory_fraction(0.75)
    d = load(db)
    y, g = d['y'].astype(np.float64), d['groups']
    items = LOADERS[db]()
    assert [os.path.basename(i['dist']) for i in items] == list(d['files'])
    S, pairs, tag = list(splits(d, 10)), N.Pairs(items), f'fs-{name}-e{epochs}-c{size}'
    del d
    os.makedirs(os.path.join(OUT, 'preds_net'), exist_ok=True)
    for s, (tr, te) in enumerate(S):
        if which != 'all' and s not in [int(x) for x in which.split(',')]:
            continue
        path = os.path.join(OUT, 'preds_net', f'{db}_{tag}_s{s}.npz')
        st = dict(np.load(path)) if os.path.exists(path) else dict(oof=np.full(len(tr), np.nan), pte=np.full(len(te), np.nan),
                                                                   ptes=np.full((3, len(te)), np.nan), tr=tr, te=te)
        F = list(GroupKFold(3).split(tr, groups=g[tr]))
        for f, (p, q) in enumerate(F):
            if f not in only:
                continue
            if np.isfinite(st['oof'][q]).all() and (inner_only or np.isfinite(st['ptes'][f]).all()):
                continue
            assert not set(g[tr[p]]) & (set(g[tr[q]]) | set(g[te]))
            t, yt = time.time(), np.full(len(y), np.nan)
            yt[tr[p]] = y[tr[p]]  # every other label is missing on purpose
            pack = M.train(pairs, yt, tr[p], name, epochs, size, 1000 + 100 * s + f, fast=True)
            st['oof'][q] = predict(pack, pairs, tr[q])
            if not inner_only:
                st['ptes'][f] = predict(pack, pairs, te)
            np.savez(path + '.tmp.npz', **st)
            os.replace(path + '.tmp.npz', path)
            m = metrics(st['oof'][q], y[tr[q]], mapped=True)
            print(f'{db} {tag} split {s} fold {f}: out-of-fold {m["srocc"]:.4f}/{m["plcc"]:.4f} ({time.time() - t:.0f}s)', flush=True)
            del pack
            torch.cuda.empty_cache()
        if np.isfinite(st['ptes']).all() and not np.isfinite(st['pte']).all():  # written once, atomically like every other save
            st['pte'] = st['ptes'].mean(0)
            np.savez(path + '.tmp.npz', **st)
            os.replace(path + '.tmp.npz', path)
    print('FR SPLIT FINISHED', flush=True)
