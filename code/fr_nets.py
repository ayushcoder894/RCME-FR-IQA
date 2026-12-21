"""Full-reference networks trained on KADID-10k only: python fr_nets.py <backbone> [epochs=6] [crop=320] [--folds=0,1,2] [--bs=8]

A siamese backbone gives feature maps of the distorted and the reference image at several depths. At each depth the projected
maps, their difference and the cosine similarity are combined, pooled with learned attention (mean and standard deviation), and a
small MLP maps the concatenation to a score. One network is trained on each of the three reference-disjoint KADID-10k folds.
Saved per network: out-of-fold scores and embeddings on KADID-10k, scores and embeddings on LIVE, CSIQ and TID2013. No label of
these three databases is read. Output: results/exp/cross_heads/fr-<tag>.npz and (embeddings) results/features/fremb_<tag>.npz"""
import os
import sys
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.model_selection import GroupKFold
import net_head as N
from cooldown import cooldown

BACKBONES = dict(cnxt='convnext_tiny.in12k_ft_in1k', cnxs='convnext_small.in12k_ft_in1k', dinos='vit_small_patch14_reg4_dinov2.lvd142m',
                 dinob='vit_base_patch14_reg4_dinov2.lvd142m', swint='swin_tiny_patch4_window7_224.ms_in22k_ft_in1k',
                 clipb='vit_base_patch16_clip_224.openai')


class FRNet(nn.Module):
    def __init__(self, name, dim=128):
        super().__init__()
        import timm
        self.vit = name.startswith('dino') or name.startswith('clipb')
        kw = dict(dynamic_img_size=True) if self.vit else {}
        if name == 'swint':
            kw = dict(strict_img_size=False)
        idx = (2, 5, 8, 11) if self.vit else (0, 1, 2, 3)
        self.bb = timm.create_model(BACKBONES[name], pretrained=True, features_only=True, out_indices=idx, **kw)
        self.nhwc = name == 'swint'
        self.ps = {'dinos': 14, 'dinob': 14, 'clipb': 16}.get(name, 32)
        ch = self.bb.feature_info.channels()
        cfg = self.bb.default_cfg if hasattr(self.bb, 'default_cfg') and self.bb.default_cfg else timm.create_model(BACKBONES[name]).default_cfg
        self.register_buffer('mu', torch.tensor(cfg['mean']).view(1, 3, 1, 1))
        self.register_buffer('sd', torch.tensor(cfg['std']).view(1, 3, 1, 1))
        self.norm = nn.ModuleList([nn.LayerNorm(c) for c in ch])
        self.proj = nn.ModuleList([nn.Linear(c, dim) for c in ch])
        self.mix = nn.ModuleList([nn.Sequential(nn.Linear(3 * dim + 1, dim), nn.GELU(), nn.Linear(dim, dim)) for _ in ch])
        self.att = nn.ModuleList([nn.Linear(2 * dim, 1) for _ in ch])
        self.head = nn.Sequential(nn.LayerNorm(2 * dim * len(ch)), nn.Linear(2 * dim * len(ch), 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def feats(self, x):
        h, w = x.shape[-2:]
        H, W = (round(h / self.ps) * self.ps, round(w / self.ps) * self.ps) if self.vit else (h, w)
        if (H, W) != (h, w):
            x = F.interpolate(x, (H, W), mode='bicubic', align_corners=False, antialias=True)
        f = self.bb((x - self.mu) / self.sd)
        return [v if self.nhwc else v.permute(0, 2, 3, 1) for v in f]

    def embed(self, d, r):
        n = len(d)
        out = []
        for k, v in enumerate(self.feats(torch.cat([d, r]))):
            v = v.flatten(1, 2)
            cos = F.cosine_similarity(v[:n].float(), v[n:].float(), dim=-1).unsqueeze(-1)
            p = self.proj[k](self.norm[k](v))
            a, b = p[:n], p[n:]
            e = self.mix[k](torch.cat([a - b, (a - b).abs(), b, 1 - cos], -1))
            w = torch.softmax(self.att[k](torch.cat([e, b], -1)).float(), 1)
            m = (w * e.float()).sum(1)
            s = ((w * (e.float() - m.unsqueeze(1)) ** 2).sum(1) + 1e-6).sqrt()
            out += [m, s]
        return torch.cat(out, -1)

    def forward(self, d, r, emb=False):
        z = self.embed(d, r)
        h = self.head[:3](z)
        s = self.head[3:](h).view(-1)
        return (s, h) if emb else s


def train(pairs, y, idx, name, epochs, size, seed, bs=8, lr=3e-4, lr_bb=3e-5, init=None, fast=False):
    """Fit on rows idx only. y is indexed by idx only. fast: channels-last memory layout and the fused optimiser (about 10 % faster)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = FRNet(name).to(N.DEV) if init is None else copy.deepcopy(init).to(N.DEV)
    if fast:
        net = net.to(memory_format=torch.channels_last)
    mu, sd = y[idx].mean(), y[idx].std()
    bb = [p for n, p in net.named_parameters() if n.startswith('bb.')]
    hd = [p for n, p in net.named_parameters() if not n.startswith('bb.')]
    for p in bb + hd:
        p.requires_grad = True
    opt = torch.optim.AdamW([dict(params=bb, lr=lr_bb), dict(params=hd, lr=lr)], weight_decay=0.02, fused=fast)
    total = epochs * (len(idx) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr_bb, lr], total_steps=total, pct_start=0.08)
    ema = copy.deepcopy(net).eval()
    ep_, np_ = list(ema.parameters()), list(net.parameters())
    amp = dict(device_type=N.DEV, dtype=torch.bfloat16)
    step, t = 0, time.time()
    for ep in range(epochs):
        net.train()
        for rows, d, r in N.batches(pairs, idx, bs, size, rng):
            t_ = torch.tensor((y[rows] - mu) / sd, dtype=torch.float32, device=N.DEV)
            with torch.autocast(**amp):
                p = net(d, r)
            p = p.float()
            pc, tc = p - p.mean(), t_ - t_.mean()
            loss = F.smooth_l1_loss(p, t_, beta=0.5) + 0.5 * (1 - (pc * tc).sum() / (pc.norm() * tc.norm() + 1e-6))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(np_, 1.0)
            opt.step(); sched.step()
            step += 1
            if step % 10 == 0:
                cooldown()
            if step % 500 == 0:
                print(f'        step {step}/{total} loss {loss.item():.3f} {time.time() - t:.0f}s', flush=True)
            k = min(0.998, step / (step + 20))
            with torch.no_grad():
                torch._foreach_lerp_(ep_, np_, 1 - k)
    print(f'      {name}: trained {len(idx)} rows, {total} steps, {time.time() - t:.0f}s', flush=True)
    return ema, mu, sd


@torch.no_grad()
def predict(pack, pairs, idx):
    """Full-image scores and 128-dimensional embeddings."""
    net, mu, sd = pack
    net.eval()
    S, H, futs = [], [], [pairs.pool.submit(pairs.get, i) for i in idx[:16]]
    for k in range(len(idx)):
        d, r = futs[k].result(); futs[k] = None
        if k + 16 < len(idx):
            futs.append(pairs.pool.submit(pairs.get, idx[k + 16]))
        with torch.autocast(N.DEV, dtype=torch.bfloat16):
            s, h = net(N.to_gpu([d]), N.to_gpu([r]), emb=True)
        S.append(s.float()); H.append(h.float())
        if k % 400 == 399:
            cooldown()
    return torch.cat(S).cpu().numpy() * sd + mu, torch.cat(H).cpu().numpy()


if __name__ == '__main__':
    from datasets import LOADERS
    from run_exp import load, metrics, OUT
    opt_ = dict(x[2:].split('=') for x in sys.argv[1:] if x.startswith('--') and '=' in x)
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    name, ep, size = a[0], int(a[1]) if len(a) > 1 else 6, int(a[2]) if len(a) > 2 else 320
    bs, folds = int(opt_.get('bs', 8)), [int(x) for x in opt_.get('folds', '0,1,2').split(',')]
    torch.cuda.set_per_process_memory_fraction(0.8)
    src = load('kadid10k')
    y, g = src['y'].astype(np.float64), src['groups']
    tag = f'{name}-e{ep}-c{size}'
    path, epath = os.path.join(OUT, 'cross_heads', f'fr-{tag}.npz'), os.path.join(N.ROOT, 'results', 'features', f'fremb_{tag}.npz')
    ckpt = os.environ.get('FR_CKPT', os.path.join(N.ROOT, '.work', 'ckpt'))
    for p_ in (ckpt, os.path.dirname(path), os.path.dirname(epath)):
        os.makedirs(p_, exist_ok=True)
    o = dict(np.load(path)) if os.path.exists(path) else dict(oof=np.full(len(y), np.nan))
    E = dict(np.load(epath)) if os.path.exists(epath) else {}
    P = N.Pairs(LOADERS['kadid10k']())
    Fk = list(GroupKFold(3).split(y, groups=g))
    for k in folds:
        if f'live{k}' in o and f'live{k}' in E:  # the embeddings are not shipped with the repository: train again if they are missing
            continue
        tr, va = Fk[k]
        assert not set(g[tr]) & set(g[va])
        pack = train(P, y, tr, name, ep, size, 700 + k, bs)
        torch.save(dict(state=pack[0].state_dict(), mu=pack[1], sd=pack[2]), os.path.join(ckpt, f'fr-{tag}_{k}.pt'))
        o['oof'][va], _ = predict(pack, P, va)
        for t in ('live', 'csiq', 'tid2013'):
            it = LOADERS[t]()
            o[f'{t}{k}'], E[f'{t}{k}'] = predict(pack, N.Pairs(it), np.arange(len(it)))
        np.savez(path, **o); np.savez_compressed(epath, **E)
        m = metrics(o['oof'][va], y[va], mapped=True)
        print(f'{tag} fold {k}: KADID-10k out-of-fold {m["srocc"]:.4f}/{m["plcc"]:.4f}', flush=True)
        del pack; torch.cuda.empty_cache()
    if all(f'live{k}' in o for k in range(3)):
        for t in ('live', 'csiq', 'tid2013'):
            o[t] = np.mean([o[f'{t}{k}'] for k in range(3)], 0)
        np.savez(path, **o)
    print('FR NET FINISHED', flush=True)
