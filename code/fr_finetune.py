"""Per-split fine-tuning of the KADID-10k networks: python fr_finetune.py <db> <split,...|all> <tag of fr_nets.py> [epochs=8] [crop=384] [--inner-only]

Same protocol and file format as net_head.py: for every outer split one network per reference-disjoint inner fold (its held-out
predictions are the out-of-fold column) and one network on all training references (test images). Each starts from a network of
fr_nets.py that was trained on KADID-10k only. Fixed number of epochs, averaged weights, no selection on held-out images, and test
labels are never passed to any function here. Output: results/exp/preds_net/<db>_ft-<tag>-e<epochs>_s<i>.npz. Resumes per network."""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.model_selection import GroupKFold
from datasets import LOADERS
from run_exp import load, splits, metrics, OUT
import net_head as N
import fr_nets as M

if __name__ == '__main__':
    inner_only = '--inner-only' in sys.argv
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    db, which, src = a[0], a[1], a[2]
    epochs, size = int(a[3]) if len(a) > 3 else 8, int(a[4]) if len(a) > 4 else 384
    assert db != 'kadid10k', 'the start networks have seen KADID-10k labels'
    torch.cuda.set_per_process_memory_fraction(0.8)
    name, d = src.split('-')[0], load(db)
    y, g = d['y'].astype(np.float64), d['groups']
    items = LOADERS[db]()
    assert [os.path.basename(i['dist']) for i in items] == list(d['files'])
    S, pairs, tag = list(splits(d, 10)), N.Pairs(items), f'ft-{src}-e{epochs}'
    start = []
    for k in range(3):
        net = M.FRNet(name)
        net.load_state_dict(torch.load(os.path.join(N.ROOT, '.work', 'ckpt', f'fr-{src}_{k}.pt'), map_location='cpu', weights_only=False)['state'])
        start.append(net)

    def run(tr, q, k, seed):
        assert not set(g[tr]) & set(g[q])
        yt = np.full(len(y), np.nan); yt[tr] = y[tr]
        return M.predict(M.train(pairs, yt, tr, name, epochs, size, seed, lr=1e-4, lr_bb=2e-5, init=start[k]), pairs, q)[0]

    for s, (tr, te) in enumerate(S):
        if which != 'all' and s not in [int(x) for x in which.split(',')]:
            continue
        path = os.path.join(OUT, 'preds_net', f'{db}_{tag}_s{s}.npz')
        st = dict(np.load(path)) if os.path.exists(path) else dict(oof=np.full(len(tr), np.nan), pte=np.full(len(te), np.nan), tr=tr, te=te)
        F = list(GroupKFold(3).split(tr, groups=g[tr]))
        for f, (p, q) in enumerate(F):
            if np.isnan(st['oof'][q]).any():
                st['oof'][q] = run(tr[p], tr[q], f, 100 * s + f); np.savez(path, **st)
        if not inner_only and np.isnan(st['pte']).any():
            st['pte'] = run(tr, te, s % 3, 100 * s + 9); np.savez(path, **st)
        m = [metrics(st['oof'][q], y[tr[q]], mapped=True) for _, q in F]
        print(f'{db} {tag} split {s}: inner-fold {np.mean([r["srocc"] for r in m]):.4f}/{np.mean([r["plcc"] for r in m]):.4f}', flush=True)
    print('FR FINETUNE FINISHED', flush=True)
