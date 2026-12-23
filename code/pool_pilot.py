"""Pilot P1 of the pool-relative line of work (development data only): python pool_pilot.py <variant> [epochs=2] [crop=256] [seed=0]

Question: PIPAL ratings are relative to the pool of one reference. Does a network that is trained only on differences inside
pools learn a scale that transfers better to a database with absolute ratings than the same network trained in the usual way?

variant  std   usual training: random batches of 8 pairs, loss on the scores themselves (as fr_nets.py)
         stdp  batches of 2 references x 4 of their distorted versions (one crop window per pool), usual loss (control: only the batches change)
         pool  the same batches, loss on scores and ratings minus their mean in the pool of the batch
         anch  as pool, and the score is s(D, R) - s(R, R): the network also scores the reference against itself

Data. Training: the PIPAL training references that E12 uses (198), minus 40 held out by RandomState(0) for development.
Development: the 40 held-out PIPAL references (pair mode and pool mode) and all of KADID-10k in pair mode (KADID-10k is the
development target for models trained on PIPAL, design record of 2026-12-23). No other database is read.
Network and optimiser: FRNet('cnxt') and the settings of fr_nets.py. Fixed number of epochs, averaged weights, nothing selected.
Output: results/exp/stage9/pool_pilot_<variant>_e<epochs>_s<seed>.json and .npz (predictions only, no ratings)."""
import os
import sys
import json
import time
import copy
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import spearmanr, pearsonr
import net_head as N
import fr_nets as M
from datasets import LOADERS
from cooldown import cooldown

OUT = os.path.join(N.ROOT, 'results', 'exp', 'stage9')
POOLS, PER = 2, 4  # references per batch, distorted versions per reference


def std_batches(pairs, idx, size, rng):
    for rows, d, r in N.batches(pairs, idx, POOLS * PER, size, rng):
        yield rows, d, r, None


def pool_batches(pairs, idx, groups, size, rng):
    """Same number of steps and images per epoch as std_batches. Each batch: POOLS references, PER distorted versions of each,
    all members of a pool with the same crop window and flip, so that they can be compared place by place."""
    by = {}
    for i in idx:
        by.setdefault(groups[i], []).append(i)
    refs, steps = sorted(by), len(idx) // (POOLS * PER)
    plan = []
    for _ in range(steps):
        rs = rng.choice(len(refs), POOLS, replace=False)
        plan.append(([i for k in rs for i in rng.choice(by[refs[k]], PER, replace=False)], [int(s) for s in rng.integers(0, 2 ** 31, POOLS) for _ in range(PER)]))

    def one(i, s):
        return N.crop_pair(*pairs.get(i), size, np.random.default_rng(s))
    q = [[pairs.pool.submit(one, i, s) for i, s in zip(*plan[k])] for k in range(min(4, steps))]
    gid = torch.arange(POOLS, device=N.DEV).repeat_interleave(PER)
    for k in range(steps):
        got = [f.result() for f in q.pop(0)]
        if k + 4 < steps:
            q.append([pairs.pool.submit(one, i, s) for i, s in zip(*plan[k + 4])])
        yield np.array(plan[k][0]), N.to_gpu([g[0] for g in got]), N.to_gpu([g[1] for g in got]), gid


def centre(v, gid):
    m = torch.zeros(POOLS, device=v.device, dtype=v.dtype).index_add_(0, gid, v) / PER
    return v - m[gid]


def corr_loss(p, t):
    pc, tc = p - p.mean(), t - t.mean()
    return 1 - (pc * tc).sum() / (pc.norm() * tc.norm() + 1e-6)


def score(net, d, r, anchor):
    s = net(d, r).float()
    if anchor:  # the reference against itself; one value per pool of the batch (every PER-th row holds a different reference)
        ru = r[::PER]
        s = s - net(ru, ru).float().repeat_interleave(PER)
    return s


def train(pairs, y, groups, idx, variant, epochs, size, seed, lr=3e-4, lr_bb=3e-5):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = M.FRNet('cnxt').to(N.DEV)
    mu, sd = y[idx].mean(), y[idx].std()
    bb = [p for n, p in net.named_parameters() if n.startswith('bb.')]
    hd = [p for n, p in net.named_parameters() if not n.startswith('bb.')]
    opt = torch.optim.AdamW([dict(params=bb, lr=lr_bb), dict(params=hd, lr=lr)], weight_decay=0.02)
    total = epochs * (len(idx) // (POOLS * PER))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr_bb, lr], total_steps=total, pct_start=0.08)
    ema = copy.deepcopy(net).eval()
    ep_, np_ = list(ema.parameters()), list(net.parameters())
    step, t0 = 0, time.time()
    for ep in range(epochs):
        net.train()
        it = std_batches(pairs, idx, size, rng) if variant == 'std' else pool_batches(pairs, idx, groups, size, rng)
        for rows, d, r, gid in it:
            t_ = torch.tensor((y[rows] - mu) / sd, dtype=torch.float32, device=N.DEV)
            with torch.autocast(N.DEV, dtype=torch.bfloat16):
                p = score(net, d, r, variant == 'anch')
            if variant in ('pool', 'anch'):
                p, t_ = centre(p, gid), centre(t_, gid)
            loss = F.smooth_l1_loss(p, t_, beta=0.5) + 0.5 * corr_loss(p, t_)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(np_, 1.0)
            opt.step(); sched.step()
            step += 1
            if step % 10 == 0:
                cooldown()
            if step % 500 == 0:
                print(f'    step {step}/{total} loss {loss.item():.3f} {time.time() - t0:.0f}s', flush=True)
            k = min(0.998, step / (step + 20))
            with torch.no_grad():
                torch._foreach_lerp_(ep_, np_, 1 - k)
    print(f'  {variant}: trained {len(idx)} rows, {total} steps, {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB', flush=True)
    return ema


@torch.no_grad()
def predict(net, pairs, idx, anchor, bs):
    """Full images, in batches (all images of PIPAL, and of KADID-10k, have one size). With anchor: s(D, R) - s(R, R)."""
    net.eval()
    out, rr = np.zeros(len(idx)), {}
    for a in range(0, len(idx), bs):
        rows = idx[a:a + bs]
        got = list(pairs.pool.map(pairs.get, rows))
        d, r = N.to_gpu([g[0] for g in got]), N.to_gpu([g[1] for g in got])
        with torch.autocast(N.DEV, dtype=torch.bfloat16):
            s = net(d, r).float()
            if anchor:
                for j, i in enumerate(rows):
                    key = pairs.items[i]['ref']
                    if key not in rr:
                        rr[key] = net(r[j:j + 1], r[j:j + 1]).float().item()
                s = s - torch.tensor([rr[pairs.items[i]['ref']] for i in rows], device=s.device)
        out[a:a + bs] = s.cpu().numpy()
        if (a // bs) % 100 == 99:
            cooldown()
    return out


def report(p, y, g):
    pc = p.copy()
    for u in np.unique(g):
        pc[g == u] -= pc[g == u].mean()
    return dict(pair_srocc=float(spearmanr(p, y)[0]), pair_plcc=float(pearsonr(p, y)[0]), pool_srocc=float(spearmanr(pc, y)[0]),
                within_srocc=float(np.mean([spearmanr(p[g == u], y[g == u])[0] for u in np.unique(g)])))


if __name__ == '__main__':
    a = sys.argv[1:]
    variant, epochs, size, seed = a[0], int(a[1]) if len(a) > 1 else 2, int(a[2]) if len(a) > 2 else 256, int(a[3]) if len(a) > 3 else 0
    assert variant in ('std', 'stdp', 'pool', 'anch')
    torch.cuda.set_per_process_memory_fraction(0.8)
    os.makedirs(OUT, exist_ok=True)
    tag = f'pool_pilot_{variant}_e{epochs}_s{seed}'
    items = LOADERS['pipal']()
    y, g = np.array([i['score'] for i in items], float), np.array([i['ref_id'] for i in items])
    refs = sorted(set(g))
    dev = set(np.random.RandomState(0).permutation(refs)[:40].tolist())
    tr, va = np.where([r not in dev for r in g])[0], np.where([r in dev for r in g])[0]
    assert not set(g[tr]) & set(g[va])
    print(f'{tag}: {len(refs)} references, {len(tr)} training rows, {len(va)} development rows', flush=True)
    P = N.Pairs(items)
    net = train(P, y, g, tr, variant, epochs, size, seed)
    res = dict(variant=variant, epochs=epochs, crop=size, seed=seed, train_rows=int(len(tr)))
    pv = predict(net, P, va, variant == 'anch', 16)
    res['pipal_dev'] = report(pv, y[va], g[va])
    print('  PIPAL development references:', json.dumps(res['pipal_dev']), flush=True)
    K = LOADERS['kadid10k']()
    yk, gk = np.array([i['score'] for i in K], float), np.array([i['ref_id'] for i in K])
    pk = predict(net, N.Pairs(K), np.arange(len(K)), variant == 'anch', 8)
    res['kadid10k'] = report(pk, yk, gk)
    print('  KADID-10k, pair mode:', json.dumps(res['kadid10k']), flush=True)
    np.savez(os.path.join(OUT, tag + '.npz'), pipal_dev_rows=va, pipal_dev=pv, kadid10k=pk)
    json.dump(res, open(os.path.join(OUT, tag + '.json'), 'w'), indent=1)
    print('POOL PILOT FINISHED', flush=True)
