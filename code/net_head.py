"""Fine-tuned network head for the RCME ensemble:
python net_head.py <db> <split,split,...|all> [init=pipal|kadid] [epochs] [crop] [--inner-only|--test-only] [--freeze=N] [--folds=0,1]
--test-only trains only the network on all training references (a stand-alone baseline; no out-of-fold column).
--freeze=N keeps the first N stages of the backbone (0: none, 1: stem, 2: stem + layer1, ...) at their initial weights.

For every outer split one network is trained on each of the same three reference-disjoint inner folds that RCME uses (its
predictions on the held-out fold are the out-of-fold column of the head) and one on all training references (predicts the test
images). The number of epochs is fixed and the averaged (EMA) weights are used, so no validation data are needed and nothing
is selected on held-out images. Test labels are never read: they are not passed to any function of this file.
Network: TOPIQ-FR (ResNet-50), initialised from the PIPAL checkpoint, or from the KADID-10k checkpoint for the other databases.
Output: results/exp/preds_net/<db>_<tag>_s<i>.npz with oof (training rows), pte (test rows), tr, te.  Resumes per network."""
import os
import sys
import time
import copy
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold

torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 2)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import LOADERS
from features import load_rgb
from cooldown import cooldown

ROOT = os.environ.get('RCME_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'exp', 'preds_net')
DEV = 'cuda'
WORKERS = int(os.environ.get('LOADER_THREADS', 3))


class Pairs:
    """uint8 image pairs decoded by threads; references are cached, distorted images are read from disk."""

    def __init__(self, items):
        self.items, self.ref = items, {}
        self.pool = ThreadPoolExecutor(WORKERS)

    def get(self, i):
        it = self.items[i]
        if it['ref'] not in self.ref:
            self.ref[it['ref']] = np.asarray(load_rgb(it['ref']))
        d, r = np.asarray(load_rgb(it['dist'])), self.ref[it['ref']]
        if r.shape != d.shape:
            from PIL import Image
            r = np.asarray(Image.fromarray(r).resize((d.shape[1], d.shape[0])))
        return d, r


def crop_pair(d, r, size, rng):
    h, w = d.shape[:2]
    ch, cw = min(size, h), min(size, w)
    a, b = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    d, r = d[a:a + ch, b:b + cw], r[a:a + ch, b:b + cw]
    if rng.random() < 0.5:
        d, r = d[:, ::-1], r[:, ::-1]
    if (ch, cw) != (size, size):  # image smaller than the crop: reflect-pad
        p = ((0, size - ch), (0, size - cw), (0, 0))
        d, r = np.pad(d, p, 'reflect'), np.pad(r, p, 'reflect')
    return d, r


def to_gpu(xs):
    return torch.from_numpy(np.stack(xs)).pin_memory().to(DEV, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)


def build(init):
    from pyiqa.archs.topiq_arch import CFANet
    return CFANet(model_name=f'cfanet_fr_{init}_res50', use_ref=True).to(DEV)


def batches(pairs, idx, bs, size, rng):
    """Shuffled training batches, decoded a few batches ahead."""
    order = rng.permutation(idx)
    order = order[:len(order) // bs * bs].reshape(-1, bs)
    seeds = rng.integers(0, 2 ** 31, order.shape)

    def one(i, s):
        return crop_pair(*pairs.get(i), size, np.random.default_rng(s))
    q = [[pairs.pool.submit(one, i, s) for i, s in zip(order[k], seeds[k])] for k in range(min(4, len(order)))]
    for k in range(len(order)):
        got = [f.result() for f in q.pop(0)]
        if k + 4 < len(order):
            q.append([pairs.pool.submit(one, i, s) for i, s in zip(order[k + 4], seeds[k + 4])])
        yield order[k], to_gpu([g[0] for g in got]), to_gpu([g[1] for g in got])


def train(pairs, y, idx, init, epochs, size, seed, freeze=0, bs=8, lr=1e-4, lr_bb=2e-5):
    """Fit on rows idx only. y is indexed by idx only."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build(init)
    mu, sd = y[idx].mean(), y[idx].std()
    stages = [('conv1', 'bn1'), ('layer1',), ('layer2',), ('layer3',), ('layer4',)][:freeze]
    for n, p in net.semantic_model.named_parameters():
        if n.split('.')[0] in sum(stages, ()):
            p.requires_grad = False
    bb = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith('semantic_model')]
    hd = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith('semantic_model')]
    opt = torch.optim.AdamW([dict(params=bb, lr=lr_bb), dict(params=hd, lr=lr)], weight_decay=1e-4)
    total = epochs * (len(idx) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr_bb, lr], total_steps=total, pct_start=0.05)
    ema = copy.deepcopy(net).eval()
    ep_ = [p for p, q in zip(ema.parameters(), net.parameters()) if q.requires_grad]
    np_ = [q for q in net.parameters() if q.requires_grad]
    scale = torch.amp.GradScaler('cuda')
    step, t = 0, time.time()
    for ep in range(epochs):
        net.train()
        net.semantic_model.eval()  # the library freezes batch norm only after the first forward pass
        for rows, d, r in batches(pairs, idx, bs, size, rng):
            t_ = torch.tensor((y[rows] - mu) / sd, dtype=torch.float32, device=DEV)
            with torch.autocast('cuda', dtype=torch.float16):
                p = net(d, r)
            p = p.float().view(-1)
            pc, tc = p - p.mean(), t_ - t_.mean()
            plcc = 1 - (pc * tc).sum() / (pc.norm() * tc.norm() + 1e-6)
            loss = F.smooth_l1_loss(p, t_, beta=0.5) + 0.5 * plcc
            opt.zero_grad(set_to_none=True)
            scale.scale(loss).backward()
            scale.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(bb + hd, 1.0)
            scale.step(opt); scale.update(); sched.step()
            step += 1
            if step % 40 == 0:
                cooldown()
            k = min(0.998, step / (step + 20))
            with torch.no_grad():
                torch._foreach_lerp_(ep_, np_, 1 - k)  # frozen batch-norm buffers stay at their initial values in both
    print(f'      trained {len(idx)} rows, {total} steps, {time.time() - t:.0f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB', flush=True)
    return ema, mu, sd


@torch.no_grad()
def predict(pack, pairs, idx):
    """Full-image predictions (batch size 1, because LIVE images differ in size)."""
    net, mu, sd = pack
    net.eval()
    out = []
    futs = [pairs.pool.submit(pairs.get, i) for i in idx[:16]]
    for k in range(len(idx)):
        d, r = futs[k].result(); futs[k] = None
        if k + 16 < len(idx):
            futs.append(pairs.pool.submit(pairs.get, idx[k + 16]))
        with torch.autocast('cuda', dtype=torch.float16):
            out.append(net(to_gpu([d]), to_gpu([r])).float().view(-1))
    return torch.cat(out).cpu().numpy() * sd + mu


if __name__ == '__main__':
    from run_exp import load, splits
    inner_only, test_only = '--inner-only' in sys.argv, '--test-only' in sys.argv
    opt_ = dict(x[2:].split('=') for x in sys.argv[1:] if x.startswith('--') and '=' in x)
    freeze, only = int(opt_.get('freeze', 0)), [int(x) for x in opt_.get('folds', '0,1,2').split(',')]
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    db, which = a[0], a[1]
    init = a[2] if len(a) > 2 else 'pipal'
    epochs, size = int(a[3]) if len(a) > 3 else 8, int(a[4]) if len(a) > 4 else 384
    assert not (db == 'kadid10k' and init == 'kadid'), 'the KADID-10k checkpoint has seen the KADID-10k test images'
    torch.cuda.set_per_process_memory_fraction(0.8)
    data = load(db)
    y, g = data['y'].astype(np.float64), data['groups']
    items = LOADERS[db]()
    assert [os.path.basename(i['dist']) for i in items] == list(data['files'])
    data = {k: data[k] for k in ('groups',)}
    pairs, tag = Pairs(items), f'topiq2-{init}-e{epochs}-c{size}' + (f'-f{freeze}' if freeze else '')
    os.makedirs(OUT, exist_ok=True)
    for s, (tr, te) in enumerate(splits(data, 10)):
        if which != 'all' and s not in [int(x) for x in which.split(',')]:
            continue
        path = os.path.join(OUT, f'{db}_{tag}_s{s}.npz')
        st = dict(np.load(path)) if os.path.exists(path) else dict(oof=np.full(len(tr), np.nan), pte=np.full(len(te), np.nan), tr=tr, te=te)
        for f, (a_, b_) in enumerate(GroupKFold(3).split(tr, groups=g[tr])):
            if f in only and not test_only and np.isnan(st['oof'][b_]).any():
                assert not set(g[tr[a_]]) & set(g[tr[b_]])
                st['oof'][b_] = predict(train(pairs, y, tr[a_], init, epochs, size, 100 * s + f, freeze), pairs, tr[b_])
                np.savez(path + '.tmp.npz', **st)
                os.replace(path + '.tmp.npz', path)
        from run_exp import metrics
        m = [metrics(st['oof'][b_], y[tr[b_]], mapped=True) for _, b_ in GroupKFold(3).split(tr, groups=g[tr]) if np.isfinite(st['oof'][b_]).all()]
        print(f'{db} {tag} split {s}: {len(m)} inner folds, SROCC {np.mean([q["srocc"] for q in m]):.4f} PLCC {np.mean([q["plcc"] for q in m]):.4f}', flush=True)
        if not inner_only and np.isnan(st['pte']).any():
            assert not set(g[tr]) & set(g[te])
            st['pte'] = predict(train(pairs, y, tr, init, epochs, size, 100 * s + 9, freeze), pairs, te)
            np.savez(path + '.tmp.npz', **st)
            os.replace(path + '.tmp.npz', path)
            print(f'{db} {tag} split {s}: test network done', flush=True)
    print('NET HEAD FINISHED', flush=True)
