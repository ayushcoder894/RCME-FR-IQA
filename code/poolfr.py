"""PoolFR: one full-reference network for databases with absolute ratings and for databases with pool-relative ratings.

python poolfr.py train --data=pipal:rel[,kadid10k:abs,...] [--loss=split|usual|within] [--anchor=1] [--bb=cnxt] [--epochs=6]
       [--crop=256] [--pools=2] [--per=4] [--seed=0] [--holdout=pipal:40] [--split=tid2013:3] [--predict=kadid10k,live]
       [--lr=3e-4] [--lr_bb=3e-5] [--lr_j=10*lr] [--wd=0.02] [--tag=name] [--overwrite=1]       (--bb=topiq: the TOPIQ-FR network)
python poolfr.py predict <tag> <db,db,...>     scores of further databases from the saved weights (no rating is read)
python poolfr.py score <tag> <db> [--final]    reads the ratings of <db>; see the guard in score()
python poolfr.py selftest [topiq]              checks of the parts on the CPU (no training)
python poolfr.py adopt <tag> cfanet_fr_pipal_res50    the public TOPIQ-FR weights as a run, for predict and score (--bb=topiq trains
                                               the same architecture from ImageNet weights)

Terms. A pool is the set of distorted versions of one reference image in a database. A database is 'abs' when its ratings are on
one scale for all pools (LIVE, CSIQ, KADID-10k) and 'rel' when every pool has the same mean rating by the way the ratings were
collected (TID2013: Swiss system inside one reference; PIPAL: Elo inside one reference).

Network. The network of fr_nets.py; the reference is encoded once for its whole pool. With --anchor=1 the score of the reference
against itself is subtracted, q = s(D, R) - s(R, R), so that an undistorted image has q = 0 for every reference.

Judgement. The rating of database k is modelled on its own standardised scale as p = a_k + b_k * q (class Judge). The first database
gives the unit of q (b = 1). Without the anchor it also gives the zero (a = 0). With the anchor the zero of q is the undistorted
image, so every database has an offset: the rating that an undistorted image would get in that study.

Loss (--loss=split). Every batch holds --pools pools with --per versions each; all members of a pool share one crop window.
For a pool of a 'rel' database the ratings do not tell the level of the pool, so the level of the prediction is replaced by the level
of the ratings, p' = p - mean(p) + mean(t) (means over the members of the pool in the batch); for a pool of an 'abs' database p' = p.
The usual loss (smooth L1 + correlation) is then applied to (p', t). For 'abs' pools this IS the usual loss. For 'rel' pools only
the differences inside the pool count: with squared error it is the minimum of the loss over a free constant per pool, that is
the within-pool part of the squared error; the between-pool part, which would ask for equal pool means, is left out.
--loss=usual: p' = p for every pool (the usual loss on the same batches). --loss=within: the level is replaced for every pool.
Note. With --loss=split and --loss=within the anchor term s(R, R) of a 'rel' pool cancels in the loss. In a run with 'rel' databases
only (or --loss=within) the anchor is therefore not trained: it changes nothing in training and acts only at prediction. With
--loss=usual no level is replaced, so s(R, R) stays in the loss and is trained (test F15). --anchor=1 also makes the offset a of the
first database a learned number that starts at a0; with one database it moves all scores alike and changes no rank correlation, but
it takes part in the training. s(R, R) is stored for every scored row (rr_<db>), so both forms can be compared from the same weights.

Output: results/exp/poolfr/<tag>.json (settings, no rating), <tag>.npz (q_<db>: scores in pair mode, in the order of load_db();
rows that were trained on or left out are NaN; rr_<db>: s(R, R) of the row's reference), weights in results/ckpt/poolfr/<tag>.pt
(not in the repository). Pool mode is computed from q afterwards (judge()): no network is involved."""
import os
import sys
import glob
import json
import time
import copy
import hashlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import net_head as N
from fr_nets import FRNet
from datasets import LOADERS
from cooldown import cooldown

DEV = os.environ.get('POOLFR_DEVICE', 'cuda')
OUT = os.path.join(N.ROOT, 'results', 'exp', 'poolfr')
CKPT = os.environ.get('POOLFR_CKPT', os.path.join(N.ROOT, 'results', 'ckpt', 'poolfr'))
COOL = int(os.environ.get('COOL_EVERY', 10))  # 0: never ask the GPU temperature (rented machine)
UNTOUCHED = ('live', 'csiq', 'tid2013', 'vclfer', 'livem', 'cid22', 'cidiq')  # scored only with --final, after the protocol is in the design record
SEED0 = 0
DRY = int(os.environ.get('POOLFR_DRY', 0))  # > 0: that many steps per epoch and pools per database, to try the code out
# Photographs that occur in two databases (check_overlap.py; results/logs/overlap_*.log).
PIPAL_DROP = ('A0028', 'A0218')  # the photographs of KADID-10k I71 and I38: never loaded
SHARED = {'pipal': ('A0165',)}  # 26 consistent keypoints with CSIQ aerial_city: never trained on
NOT_TOGETHER = [{'tid2013', 'live'}]  # both hold Kodak photographs: one is not trained on when the other is predicted
KNOWN = ('data', 'loss', 'anchor', 'bb', 'epochs', 'crop', 'pools', 'per', 'seed', 'lr', 'lr_bb', 'lr_j', 'wd', 'holdout', 'split',
         'predict', 'tag', 'overwrite', 'rows', 'level')
PUBLIC = {'cfanet_fr_pipal_res50': [('pipal', 'rel')], 'cfanet_fr_kadid_res50': [('kadid10k', 'abs')]}  # public TOPIQ-FR weights: trained on


def load_db(name):
    """Items of a database in a fixed order. PIPAL: the public training references without the two that KADID-10k also has; this does
    not depend on the files in results/exp/stage8, which are not in the repository."""
    if name != 'pipal':
        return LOADERS[name]()
    its = [i for i in LOADERS[name](True) if i['ref_id'] not in PIPAL_DROP]
    assert len({i['ref_id'] for i in its}) == 198 and len(its) == 22968
    return its


def to_dev(xs):
    t = torch.from_numpy(np.stack(xs))
    if DEV == 'cuda':
        t = t.pin_memory().to(DEV, non_blocking=True)
    return t.permute(0, 3, 1, 2).float().div_(255)


def amp():
    return torch.autocast('cuda', dtype=torch.bfloat16) if DEV == 'cuda' else torch.autocast('cpu', enabled=False)


class PoolFRNet(FRNet):
    """FRNet with the two halves of the comparison separated: a reference is encoded once for its whole pool."""

    def tokens(self, x):
        out = []
        for k, v in enumerate(self.feats(x)):
            v = v.flatten(1, 2)
            out.append((v, self.proj[k](self.norm[k](v))))
        return out

    def compare(self, Td, Tr):
        out = []
        for k, ((vd, a), (vr, b)) in enumerate(zip(Td, Tr)):
            cos = F.cosine_similarity(vd.float(), vr.float(), dim=-1).unsqueeze(-1)
            e = self.mix[k](torch.cat([a - b, (a - b).abs(), b, 1 - cos], -1))
            w = torch.softmax(self.att[k](torch.cat([e, b], -1)).float(), 1)
            m = (w * e.float()).sum(1)
            s = ((w * (e.float() - m.unsqueeze(1)) ** 2).sum(1) + 1e-6).sqrt()
            out += [m, s]
        z = torch.cat(out, -1).float()
        with torch.autocast(z.device.type, enabled=False):  # the score in full precision: differences inside a pool are small,
            return self.head(z).view(-1)                    # and bfloat16 keeps 8 bits only

    def pool_scores(self, d, r, per, anchor):
        """d: pools * per distorted crops, pool after pool; r: one reference crop per pool. Returns s(D, R) [- s(R, R)]."""
        n = len(d)
        T = self.tokens(torch.cat([d, r]))
        Td, Tr = [(v[:n], p[:n]) for v, p in T], [(v[n:], p[n:]) for v, p in T]
        s = self.compare(Td, [(v.repeat_interleave(per, 0), p.repeat_interleave(per, 0)) for v, p in Tr])
        if anchor:
            s = s - self.compare(Tr, Tr).repeat_interleave(per)
        return s

    def rep(self, T, n):
        """The tokens of one reference for n distorted images."""
        return [(v.expand(n, -1, -1), p.expand(n, -1, -1)) for v, p in T]


class PoolTOPIQ(nn.Module):
    """The TOPIQ-FR network (class CFANet of the pyiqa package, ResNet50) with the same two halves as PoolFRNet. Without `weights`
    the backbone starts from ImageNet and the rest is new; with weights='cfanet_fr_pipal_res50' the public weights trained on PIPAL
    are loaded. compare() repeats CFANet.forward_cross_attention after the backbone step by step; `selftest topiq` checks that both
    give the same score. As in the TOPIQ code the batch norm of the backbone is fixed."""

    def __init__(self, weights=None):
        super().__init__()
        from pyiqa.archs.topiq_arch import CFANet
        c = CFANet(semantic_model_name='resnet50', model_name=weights or 'cfanet_fr_pipal_res50', backbone_pretrain=weights is None,
                   use_ref=True, pretrained=weights is not None)
        self.bb = c.semantic_model
        del c.semantic_model
        self.cfa = c
        self.train(False)

    def train(self, mode=True):
        super().train(mode)
        self.bb.eval()
        return self

    def tokens(self, x):
        return self.bb(self.cfa.preprocess(x))

    def compare(self, Fd, Fr):
        c = self.cfa
        th, tw = Fd[-1].shape[2:]
        pos = torch.cat((c.h_emb.repeat(1, 1, 1, c.w_emb.shape[3]), c.w_emb.repeat(1, 1, c.h_emb.shape[2], 1)), 1)
        toks = []
        for i in reversed(range(len(Fd))):
            diff = c.dist_func(Fd[i], Fr[i])
            f = torch.cat([Fd[i], Fr[i], diff], 1) * c.weight_pool[i](diff)
            if f.shape[2] > th and f.shape[3] > tw:
                f = F.adaptive_avg_pool2d(f, (th, tw))
            pe = F.interpolate(pos, size=f.shape[2:], mode='bicubic', align_corners=False).flatten(2).permute(2, 0, 1)
            toks.append(c.sa_attn_blks[i](c.dim_reduce[i](f).flatten(2).permute(2, 0, 1) + pe))
        q = toks[0]
        for i in range(len(toks) - 1):
            q = c.attn_blks[i](q, toks[i + 1])
        z = c.attn_pool(q).mean(0).float()
        with torch.autocast(z.device.type, enabled=False):
            return c.score_linear(z).view(-1)

    def pool_scores(self, d, r, per, anchor):
        n = len(d)
        T = self.tokens(torch.cat([d, r]))
        Td, Tr = [f[:n] for f in T], [f[n:] for f in T]
        s = self.compare(Td, [f.repeat_interleave(per, 0) for f in Tr])
        if anchor:
            s = s - self.compare(Tr, Tr).repeat_interleave(per)
        return s

    def rep(self, T, n):
        return [f.expand(n, -1, -1, -1) for f in T]


class Judge(nn.Module):
    """Offset and scale between q and the standardised ratings of each database: p = a + b * q. The first database gives the unit
    (b = 1) and, without the anchor, the zero (a = 0). With the anchor every offset is free and starts at a0."""

    def __init__(self, n, anchor=0, a0=None):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(a0, dtype=torch.float32) if anchor and a0 is not None else torch.zeros(n))
        self.logb = nn.Parameter(torch.zeros(n))
        self.register_buffer('free_a', torch.tensor([1.0 if anchor else 0.0] + [1.0] * (n - 1)))
        self.register_buffer('free_b', torch.tensor([0.0] + [1.0] * (n - 1)))

    def forward(self, db):
        return (self.a * self.free_a)[db], torch.exp(self.logb * self.free_b)[db]


class Model(nn.Module):
    def __init__(self, bb, n_db, anchor=0, a0=None, weights=None):
        super().__init__()
        self.net, self.judge = PoolTOPIQ(weights) if bb == 'topiq' else PoolFRNet(bb), Judge(n_db, anchor, a0)


def corr_loss(p, t):
    pc, tc = p - p.mean(), t - t.mean()
    return 1 - (pc * tc).sum() / (pc.norm() * tc.norm() + 1e-6)


def loss_fn(q, t, a, b, free, pools, per):
    """q, t: pools * per values, pool after pool. a, b, free: one value per pool. free = 1: the ratings do not tell the level of this
    pool, so the level of its prediction is replaced by the level of its ratings. Then the usual loss."""
    P, T = a.view(pools, 1) + b.view(pools, 1) * q.view(pools, per), t.view(pools, per)
    p = (P - free.view(pools, 1) * (P.mean(1, keepdim=True) - T.mean(1, keepdim=True))).flatten()
    return F.smooth_l1_loss(p, t, beta=0.5) + 0.5 * corr_loss(p, t)


def rank_loss(q, t, pools, per):
    """Comparison method (alternatives.py): fidelity loss on all pairs of versions of the same reference (UNIQUE, A-FINE). Only the order
    of the two ratings is used; the predicted probability is Phi((q_i - q_j) / sqrt(2)), a Thurstone model."""
    i, j = torch.triu_indices(per, per, 1, device=q.device)
    Q, Y = q.float().view(pools, per), t.view(pools, per)
    ph = torch.special.ndtr((Q[:, i] - Q[:, j]) / 2 ** 0.5)
    y = 0.5 * (torch.sign(Y[:, i] - Y[:, j]) + 1)
    return (1 - torch.sqrt(y * ph + 1e-8) - torch.sqrt((1 - y) * (1 - ph) + 1e-8)).mean()


def crop_pool(ds, r, size, rng):
    """One window and one flip for the reference and all its versions."""
    h, w = r.shape[:2]
    ch, cw = min(size, h), min(size, w)
    a, b = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
    flip = rng.random() < 0.5

    def cut(x):
        x = x[a:a + ch, b:b + cw]
        if flip:
            x = x[:, ::-1]
        if (ch, cw) != (size, size):  # image smaller than the crop: reflect-pad
            x = np.pad(x, ((0, size - ch), (0, size - cw), (0, 0)), 'reflect')
        return np.ascontiguousarray(x)
    return [cut(d) for d in ds], cut(r)


def epoch_plan(by_ref, per, pools, rng):
    """Every training image once per epoch: each pool is cut into random groups of `per` versions (a remainder is completed with
    other versions of the same pool); the groups of all databases are shuffled and put into batches of `pools` groups (up to
    pools - 1 groups are left over per epoch). Every pool needs at least `per` versions."""
    chunks = []
    for rows in by_ref.values():
        rows = rng.permutation(rows)
        k = len(rows) // per
        chunks += [rows[i * per:(i + 1) * per] for i in range(k)]
        if len(rows) % per and k:
            rest = rows[k * per:]
            chunks.append(np.concatenate([rest, rng.choice(rows[:k * per], per - len(rest), replace=False)]))
    order = rng.permutation(len(chunks))
    order = order[:len(order) // pools * pools].reshape(-1, pools)
    return [[chunks[j] for j in b] for b in order]


def batches(pairs, plan, size, rng):
    seeds = rng.integers(0, 2 ** 31, (len(plan), len(plan[0])))

    def one(chunk, s):
        got = [pairs.get(i) for i in chunk]
        return crop_pool([g[0] for g in got], got[0][1], size, np.random.default_rng(s))

    def submit(k):
        return [pairs.pool.submit(one, c, s) for c, s in zip(plan[k], seeds[k])]
    q = [submit(k) for k in range(min(4, len(plan)))]
    for k in range(len(plan)):
        got = [f.result() for f in q.pop(0)]
        if k + 4 < len(plan):
            q.append(submit(k + 4))
        yield np.concatenate(plan[k]), to_dev([x for g in got for x in g[0]]), to_dev([g[1] for g in got])


def split_rows(groups, s, frac=0.8):
    """Training rows of the reference-disjoint split s; the same draw as run_exp.splits."""
    ug = np.unique(groups)
    tr_g = set(np.random.RandomState(SEED0 + s).choice(ug, int(round(frac * len(ug))), replace=False))
    return np.array([g in tr_g for g in groups])


def flags(name, g, holdout, split):
    """Per row of one database (g: its reference): is it trained on, is it held out. A row can be neither (SHARED). No rating is read."""
    keep = np.ones(len(g), bool)
    if name in holdout:  # development: the same draw as code/pool_pilot.py
        refs = sorted(set(g))
        assert 0 < holdout[name] < len(refs), f'--holdout={name}:{holdout[name]} with {len(refs)} references'
        out = set(np.random.RandomState(0).permutation(refs)[:holdout[name]].tolist())
        keep &= np.array([r not in out for r in g])
    if name in split:
        keep &= split_rows(g, split[name])
    return keep & ~np.isin(g, list(SHARED.get(name, ()))), ~keep


def gather(spec, holdout, split):
    """spec: [(db, 'abs'|'rel')]. Returns the items of all databases without their ratings, and per row: rating (NaN unless the row
    is trained on), database index, pool key, training flag, held-out flag."""
    items, y, db, key, train, held = [], [], [], [], [], []
    for k, (name, kind) in enumerate(spec):
        its = load_db(name)
        g = np.array([i['ref_id'] for i in its])
        tr, ho = flags(name, g, holdout, split)
        yk = np.array([i['score'] for i in its], float)
        yk[~tr] = np.nan
        items += [dict(dist=i['dist'], ref=i['ref'], ref_id=i['ref_id']) for i in its]
        y += yk.tolist()
        db += [k] * len(its)
        key += [f'{name}/{r}' for r in g]
        train += tr.tolist()
        held += ho.tolist()
    return items, np.array(y, float), np.array(db), np.array(key), np.array(train), np.array(held)


def select_rows(cfg, y, key, tr):
    with np.load(os.path.join(OUT, {'d': 'f7', 'n': 'f9'}.get(cfg['rows'][0], '') + '_rows.npz' if cfg['data'][0][0] == 'kadid10k' else 'f8_rows.npz')) as z:
        keep = z[cfg['rows']]
    assert len(cfg['data']) == 1 and not cfg['holdout'] and not cfg['split'] and keep.dtype == bool and keep.shape == tr.shape and not (keep & ~tr).any()
    y = np.where(keep, y, np.nan)
    if not cfg['level']:
        m = y[keep].mean()
        for k in np.unique(key[keep]):
            r = keep & (key == k)
            y[r] += m - y[r].mean()
    return y, keep


def held_hash(key, held):
    return hashlib.sha1('|'.join(sorted(set(key[held].tolist()))).encode()).hexdigest()[:16]


def train(cfg, resume=None):
    torch.manual_seed(cfg['seed'])
    rng = np.random.default_rng(cfg['seed'])
    spec = cfg['data']
    items, y, db, key, tr, held = gather(spec, cfg['holdout'], cfg['split'])
    if 'rows' in cfg:  # controlled experiment (dose.py): a stored selection of rows; level=0 removes the mean rating of every pool
        y, tr = select_rows(cfg, y, key, tr)
    idx = np.where(tr)[0]
    stats = [(float(y[idx][db[idx] == k].mean()), float(y[idx][db[idx] == k].std())) for k in range(len(spec))]
    t_all = np.full(len(y), np.nan)
    t_all[idx] = [(y[i] - stats[db[i]][0]) / stats[db[i]][1] for i in idx]
    by_ref = {}
    for i in idx:
        by_ref.setdefault(key[i], []).append(i)
    pools, per = cfg['pools'], cfg['per']
    small = [k for k, v in by_ref.items() if len(v) < per]
    assert not small, f'pools with fewer than {per} training versions: {small[:5]}'
    # the offset of a database starts at the rating of its best versions: mean over its pools of the highest standardised rating
    a0 = [float(np.mean([t_all[v].max() for k, v in by_ref.items() if k.startswith(name + '/')])) for name, _ in spec]
    free = torch.tensor([cfg['loss'] == 'within' or (cfg['loss'] == 'split' and kind == 'rel') for _, kind in spec], dtype=torch.float32, device=DEV)
    dbt = torch.tensor(db, device=DEV)
    model = Model(cfg['bb'], len(spec), cfg['anchor'], a0).to(DEV)
    bb = [p for n, p in model.named_parameters() if n.startswith('net.bb.')]
    hd = [p for n, p in model.named_parameters() if n.startswith('net.') and not n.startswith('net.bb.')]
    jd = list(model.judge.parameters())
    assert len(bb) + len(hd) + len(jd) == len(list(model.parameters()))
    groups = [dict(params=bb, lr=cfg['lr_bb']), dict(params=hd, lr=cfg['lr']), dict(params=jd, lr=cfg['lr_j'], weight_decay=0.0)]
    off = None
    if cfg['loss'] == 'offset':  # comparison method (alternatives.py): one free offset per training pool, not used for prediction
        names = {k: n for n, k in enumerate(by_ref)}
        pool_no = torch.tensor([names.get(k, -1) for k in key], device=DEV)
        off = nn.Parameter(torch.zeros(len(names), device=DEV))
        groups.append(dict(params=[off], lr=cfg['lr_j'], weight_decay=0.0))
    opt = torch.optim.AdamW(groups, weight_decay=cfg.get('wd', 0.02))
    steps = len(epoch_plan(by_ref, per, pools, np.random.default_rng(0)))
    steps = min(steps, DRY) if DRY else steps
    total = cfg['epochs'] * steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[cfg['lr_bb'], cfg['lr'], cfg['lr_j']] + [cfg['lr_j']] * (off is not None), total_steps=total, pct_start=0.08)
    ema = copy.deepcopy(model).eval()
    ep_, np_ = list(ema.parameters()), list(model.parameters())
    pairs = N.Pairs(items)
    step, t0, ep0 = 0, time.time(), 0
    same = {k: v for k, v in cfg.items() if k != 'run'}
    if resume and os.path.exists(resume):  # a run that was broken off goes on after its last full epoch
        ck = torch.load(resume, map_location=DEV, weights_only=False)
        assert ck['cfg'] == json.loads(json.dumps(same)) and ck['steps'] == steps, 'the saved state belongs to other settings'
        model.load_state_dict(ck['model']); ema.load_state_dict(ck['ema']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        rng.bit_generator.state = ck['rng']
        if off is not None:
            off.data.copy_(ck['off'])
        torch.set_rng_state(ck['torch_rng'])
        step, ep0 = ck['step'], ck['ep']
        cfg['resumed'] = cfg.get('resumed', []) + [dict(after_epoch=ep0, run_before=ck['run'])]
        print(f'  goes on after epoch {ep0} (step {step}) of run {ck["run"]}', flush=True)
    print(f'  {len(idx)} training rows in {len(by_ref)} pools, {steps} steps per epoch, {total} steps; offsets start at {np.round(a0, 3).tolist()}', flush=True)
    for ep in range(ep0, cfg['epochs']):
        model.train()
        plan = epoch_plan(by_ref, per, pools, rng)[:steps]
        for rows, d, r in batches(pairs, plan, cfg['crop'], rng):
            t_ = torch.tensor(t_all[rows], dtype=torch.float32, device=DEV)
            assert bool(torch.isfinite(t_).all()), 'a row without a training rating reached the loss'
            dbp = dbt[torch.as_tensor(rows[::per], device=DEV)]
            with amp():
                q = model.net.pool_scores(d, r, per, cfg['anchor'])
            a, b = model.judge(dbp)
            if off is not None:
                a = a + off[pool_no[torch.as_tensor(rows[::per], device=DEV)]]
            loss = rank_loss(q, t_, pools, per) if cfg['loss'] == 'rank' else loss_fn(q, t_, a, b, free[dbp], pools, per)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(np_, 1.0)
            opt.step(); sched.step()
            step += 1
            if COOL and step % COOL == 0:
                cooldown()
            if step % 500 == 0:
                print(f'    step {step}/{total} loss {loss.item():.3f} {time.time() - t0:.0f}s', flush=True)
            k = min(0.998, step / (step + 20))
            with torch.no_grad():
                torch._foreach_lerp_(ep_, np_, 1 - k)
        if resume and ep + 1 < cfg['epochs']:
            torch.save(dict(cfg=json.loads(json.dumps(same)), steps=steps, model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                            sched=sched.state_dict(), rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(), step=step, ep=ep + 1,
                            run=cfg['run'], **({} if off is None else dict(off=off.detach()))), resume + '.tmp')
            os.replace(resume + '.tmp', resume)
            if os.environ.get('POOLFR_STOP_AFTER') == str(ep + 1):
                raise SystemExit(f'stopped after epoch {ep + 1} (POOLFR_STOP_AFTER)')
    peak = torch.cuda.max_memory_allocated() / 1e9 if DEV == 'cuda' else 0
    print(f'  trained {total} steps in {time.time() - t0:.0f}s, peak {peak:.1f} GB', flush=True)
    with torch.no_grad():
        ja, jb = ema.judge(torch.arange(len(spec), device=DEV))
    info = dict(stats=stats, judge=dict(a0=a0, a=ja.tolist(), b=jb.tolist()), held=held_hash(key, held),
                rows={name: [int((db == k).sum()), int((tr & (db == k)).sum()), int((held & (db == k)).sum())] for k, (name, _) in enumerate(spec)})
    return ema, info, dict(items=items, held=held, db=db)


@torch.no_grad()
def predict(net, items, anchor, bs=8):
    """Pair-mode scores of all items on full images: q = s(D, R) - s(R, R) with the anchor, s(D, R) without it. Also returns s(R, R)
    for every row, so that the other form follows from the same weights. The reference is encoded once per pool (and image size)."""
    net.eval()
    P, out, rr, by = N.Pairs(items), np.full(len(items), np.nan), np.full(len(items), np.nan), {}
    for i, it in enumerate(items):
        by.setdefault(it['ref'], []).append(i)
    for n, rows in enumerate(list(by.values())[:DRY] if DRY else by.values()):
        got = list(P.pool.map(P.get, rows))
        shapes = {}
        for j, g in enumerate(got):
            shapes.setdefault(g[0].shape, []).append(j)
        for js in shapes.values():
            with amp():
                Tr = net.tokens(to_dev([got[js[0]][1]]))
                srr = net.compare(Tr, Tr)
                for a in range(0, len(js), bs):
                    part = js[a:a + bs]
                    Td = net.tokens(to_dev([got[j][0] for j in part]))
                    s = net.compare(Td, net.rep(Tr, len(part)))
                    out[[rows[j] for j in part]] = (s - srr if anchor else s).cpu().numpy()
            rr[[rows[j] for j in js]] = float(srr)
        if COOL and n % 3 == 2:
            cooldown()
    assert DRY or not np.isnan(out).any()
    return out, rr


def judge(q, g, mode='pool', lam=1.0, mu=None):
    """Pool mode from pair-mode scores, without any rating.
    pool: q minus the estimated mean of the pool. For a complete pool (lam = 1) that is the mean of its members. For a part of a rated
          pool (n of N members given) the estimate is mu + lam * (mean of the given members - mu), with lam = n / N + (1 - n / N) * rho;
          rho is the slope of the mean of the hidden members on the mean of the given ones, from training pools, and mu the mean of
          q over all pools (default: over the rows given here). lam = 0 is pair mode.
    z: z-score inside the pool. rank: (rank - 0.5) / pool size."""
    from scipy.stats import rankdata
    out = np.array(q, float)
    mu = float(np.nanmean(out)) if mu is None else mu
    for u in np.unique(g):
        m = g == u
        v = out[m]
        out[m] = v - (mu + lam * (v.mean() - mu)) if mode == 'pool' else (v - v.mean()) / (v.std() + 1e-9) if mode == 'z' else (rankdata(v) - 0.5) / len(v)
    return out


def tag_of(cfg):
    d = '+'.join(f'{n}_{k}' for n, k in cfg['data'])
    h = ''.join(f'-ho{n}{v}' for n, v in cfg['holdout'].items()) + ''.join(f'-sp{n}{v}' for n, v in cfg['split'].items())
    extra = ''.join(f'-{k.replace("_", "")}{cfg[k]:g}' for k, v in (('lr', 3e-4), ('lr_bb', 3e-5), ('lr_j', 10 * cfg['lr']), ('wd', 0.02)) if cfg[k] != v)
    return f'{d}{h}-{cfg["loss"]}{"-anch" if cfg["anchor"] else ""}-{cfg["bb"]}-e{cfg["epochs"]}-c{cfg["crop"]}-p{cfg["pools"]}x{cfg["per"]}{extra}-s{cfg["seed"]}'


def save_scores(tag, run, new):
    """Adds arrays to <tag>.npz. The file belongs to one training run: arrays of another run are never mixed in."""
    path = os.path.join(OUT, tag + '.npz')
    old = {}
    if os.path.exists(path):
        with np.load(path) as z:  # closed before the file is replaced
            old = {k: z[k] for k in z.files}
    assert not old or str(old['run']) == run, f'{path} holds scores of another training run'
    old.update(new, run=np.array(run))
    tmp = os.path.join(OUT, tag + '.tmp.npz')
    np.savez(tmp, **old)
    os.replace(tmp, path)


def check_names(cfg, dbs):
    names = [n for n, _ in cfg['data']]
    for p in dbs:
        assert p in LOADERS, f'unknown database {p}'
        for t in names:
            assert {p, t} not in NOT_TOGETHER, f'{t} was trained on and shares photographs with {p}'


def predict_dbs(model, cfg, dbs, tag, held):
    """held: items, held-out flag and database index of all rows of the training databases (from gather)."""
    names = [n for n, _ in cfg['data']]
    for name in sorted(dbs, key=lambda n: n not in names):  # the held-out rows of the training databases first
        t0 = time.time()
        if name in names:  # only rows that were held out
            m = held['db'] == names.index(name)
            rows = np.where(m & held['held'])[0]
            if not len(rows):
                print(f'  {name}: no held-out rows, nothing to predict', flush=True)
                continue
            q, rr = np.full(int(m.sum()), np.nan), np.full(int(m.sum()), np.nan)
            q[rows - np.where(m)[0][0]], rr[rows - np.where(m)[0][0]] = predict(model.net, [held['items'][i] for i in rows], cfg['anchor'])
        else:
            q, rr = predict(model.net, [dict(dist=i['dist'], ref=i['ref'], ref_id=i['ref_id']) for i in load_db(name)], cfg['anchor'])
        save_scores(tag, cfg['run'], {f'q_{name}': q, f'rr_{name}': rr})
        print(f'  {name}: {int((~np.isnan(q)).sum())} scores in {time.time() - t0:.0f}s', flush=True)


def score(tag, name, final):
    """Reads ratings. Guard: a database of UNTOUCHED is scored only with --final, and every scoring is written to scorings.log before
    any rating is read."""
    from scipy.stats import spearmanr, pearsonr
    from run_exp import metrics
    cfg = json.load(open(os.path.join(OUT, tag + '.json')))
    assert name in LOADERS, f'unknown database {name}'
    if name in UNTOUCHED and not final:
        raise SystemExit(f'{name} is an untouched test database: write the protocol into the design record first, then use --final')
    with np.load(os.path.join(OUT, tag + '.npz')) as z:
        assert str(z['run']) == cfg['run'], 'scores and settings come from different training runs'
        assert f'q_{name}' in z.files, f'no scores of {name}: run predict first'
        q, rr = z[f'q_{name}'], z[f'rr_{name}']
    names = [n for n, _ in cfg['data']]
    m = ~np.isnan(q)
    assert m.all() or name in names or tag.startswith('dry-'), 'incomplete scores'
    with open(os.path.join(OUT, 'scorings.log'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {tag} {name} {"final" if final else "development"}\n')
    its = load_db(name)
    assert len(its) == len(q)
    y, g = np.array([i['score'] for i in its], float), np.array([i['ref_id'] for i in its])
    if name in names and not tag.startswith('dry-'):  # exactly the held-out rows of the training run must have a score
        assert (flags(name, g, cfg['holdout'], cfg['split'])[1] == m).all(), 'the scored rows are not the held-out rows'
    q, rr, y, g = q[m], rr[m], y[m], g[m]
    res = dict(tag=tag, db=name, rows=int(m.sum()), pools=int(len(set(g))), final=bool(final), pair=metrics(q, y, mapped=True))
    for mode in ('pool', 'z', 'rank'):
        res[mode] = metrics(judge(q, g, mode), y, mapped=True)
    ug = np.unique(g)
    res['within_srocc'] = float(np.mean([spearmanr(q[g == u], y[g == u])[0] for u in ug]))
    # levels: do the pool means of the scores follow the pool means of the ratings, and how much of the variance lies between pools
    qm, ym = np.array([q[g == u].mean() for u in ug]), np.array([y[g == u].mean() for u in ug])
    res['levels'] = dict(pearson=float(pearsonr(qm, ym)[0]), spearman=float(spearmanr(qm, ym)[0]), sd_share_scores=float(qm.std() / q.std()),
                         sd_share_ratings=float(ym.std() / y.std()))
    other = q + rr if cfg['anchor'] else q - rr  # the other form of the score from the same weights
    res['other_form'] = dict(form='s(D,R)' if cfg['anchor'] else 's(D,R) - s(R,R)', pair=metrics(other, y, mapped=True),
                             levels_pearson=float(pearsonr(np.array([other[g == u].mean() for u in ug]), ym)[0]))
    rng, diff = np.random.default_rng(0), []
    where = {u: np.where(g == u)[0] for u in ug}
    qc = judge(q, g, 'pool')
    for _ in range(2000):  # whole pools are drawn
        rows = np.concatenate([where[u] for u in rng.choice(ug, len(ug))])
        diff.append(spearmanr(qc[rows], y[rows])[0] - spearmanr(q[rows], y[rows])[0])
    res['pool_minus_pair_srocc'] = dict(value=res['pool']['srocc'] - res['pair']['srocc'], ci95=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))])
    json.dump(res, open(os.path.join(OUT, f'score_{tag}_{name}.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1), flush=True)
    return res


def selftest():
    """Checks on the CPU with random images; no training, no rating."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = Model('cnxt', 2, 1, [1.5, 2.0]).to(DEV).eval()
    net = model.net
    pools, per = 2, 3
    d, r = torch.rand(pools * per, 3, 96, 128, device=DEV), torch.rand(pools, 3, 96, 128, device=DEV)
    with torch.no_grad():
        a = net.pool_scores(d, r, per, False)
        b = FRNet.forward(net, d, r.repeat_interleave(per, 0)).float()
        c = net.pool_scores(r.repeat_interleave(per, 0), r, per, True)
    print(f'1. pool scores equal the pair-wise network: max difference {float((a - b).abs().max()):.2e}')
    print(f'2. anchored score of a reference against itself: max |q| {float(c.abs().max()):.2e}')
    assert float((a - b).abs().max()) < 1e-4 and float(c.abs().max()) < 1e-4
    q, t = torch.randn(pools * per), torch.randn(pools * per)
    one, zero = torch.ones(pools), torch.zeros(pools)
    usual = F.smooth_l1_loss(q, t, beta=0.5) + 0.5 * corr_loss(q, t)
    l_abs = loss_fn(q, t, zero, one, zero, pools, per)
    print(f'3. absolute pools: the loss is the usual loss: {float(l_abs):.6f} = {float(usual):.6f}')
    assert abs(float(l_abs - usual)) < 1e-6
    free = torch.tensor([0.0, 1.0])  # first pool absolute, second pool-relative
    shift = torch.tensor([5.0, -3.0]).repeat_interleave(per)  # a level added to each pool
    l0 = loss_fn(q, t, zero, one, free, pools, per)
    l1 = loss_fn(q + shift * torch.tensor([0.0, 1.0]).repeat_interleave(per), t, zero, one, free, pools, per)
    l2 = loss_fn(q + shift * torch.tensor([1.0, 0.0]).repeat_interleave(per), t, zero, one, free, pools, per)
    print(f'4. split loss: a level added to the pool-relative pool changes it by {float(l1 - l0):.2e}, to the absolute pool by {float(l2 - l0):.3f}')
    assert abs(float(l1 - l0)) < 1e-5 and float(l2 - l0) > 0.1
    Q, T = q.view(pools, per), t.view(pools, per)
    prof = min(float(((Q[1] - T[1] - c_) ** 2).mean()) for c_ in np.linspace(-3, 3, 6001))  # squared error with a free constant
    cen = float((((Q[1] - Q[1].mean()) - (T[1] - T[1].mean())) ** 2).mean())
    print(f'5. squared error: minimum over a free constant per pool {prof:.6f} = error of the centred values {cen:.6f}')
    assert abs(prof - cen) < 1e-5
    by = {f'r{k}': list(range(k * 10, k * 10 + 10)) for k in range(5)}
    plan = epoch_plan(by, 4, 2, rng)
    seen = np.concatenate([c for bt in plan for c in bt])
    ok = all(len({i // 10 for i in c}) == 1 for bt in plan for c in bt)
    print(f'6. epoch plan: {len(plan)} batches, every group inside one pool: {ok}, distinct rows used {len(set(seen.tolist()))} of 50')
    assert ok
    img = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
    ds, rr = crop_pool([img, img], img, 48, np.random.default_rng(1))
    print(f'7. one window for a pool: {bool((ds[0] == rr).all() and (ds[1] == rr).all())}, crop shape {rr.shape}')
    assert (ds[0] == rr).all()
    g = np.repeat(np.arange(3), 4)
    v = rng.normal(size=12) + np.repeat([0.0, 5.0, -5.0], 4)
    print(f'8. judge: pool means after pool mode {np.round([judge(v, g)[g == u].mean() for u in range(3)], 6).tolist()}; '
          f'lam = 0 keeps the order of pair mode: {bool((np.argsort(judge(v, g, lam=0)) == np.argsort(v)).all())}; '
          f'mean rank {np.round([judge(v, g, "rank")[g == u].mean() for u in range(3)], 3).tolist()}')
    ja, jb = model.judge(torch.tensor([0, 1], device=DEV))
    ka, kb = Judge(2, 0)(torch.tensor([0, 1]))
    print(f'9. judgement at the start: with the anchor offsets {ja.tolist()}, scales {jb.tolist()}; without it offsets {ka.tolist()}, scales {kb.tolist()}')
    assert ja.tolist() == [1.5, 2.0] and ka.tolist() == [0.0, 0.0]
    for p in model.judge.parameters():
        p.data += 1.0
    ja, jb = model.judge(torch.tensor([0, 1], device=DEV))
    ka, kb = Judge(2, 0), None
    for p in ka.parameters():
        p.data += 1.0
    ka, kb = ka(torch.tensor([0, 1]))
    print(f'10. after a change of all judgement parameters by 1: with the anchor offsets {np.round(ja.tolist(), 3).tolist()}, scales {np.round(jb.tolist(), 3).tolist()}; '
          f'without it offsets {ka.tolist()}, scales {np.round(kb.tolist(), 3).tolist()}')
    assert abs(float(jb[0]) - 1) < 1e-6 and float(ka[0]) == 0 and abs(float(kb[0]) - 1) < 1e-6
    print('SELFTEST PASSED')


def selftest_topiq():
    """The split form of the TOPIQ network against the class of the pyiqa package, with the public PIPAL weights, random images, CPU."""
    from pyiqa.archs.topiq_arch import CFANet
    torch.manual_seed(0)
    ref = CFANet(semantic_model_name='resnet50', model_name='cfanet_fr_pipal_res50', use_ref=True, pretrained=True).eval()
    net = PoolTOPIQ('cfanet_fr_pipal_res50').eval()
    pools, per = 2, 3
    d, r = torch.rand(pools * per, 3, 160, 224), torch.rand(pools, 3, 160, 224)
    with torch.no_grad():
        a = net.pool_scores(d, r, per, False)
        b = ref(d, r.repeat_interleave(per, 0)).view(-1)
        c = net.pool_scores(r.repeat_interleave(per, 0), r, per, True)
        e = net.compare(net.rep(net.tokens(d[:1]), 3), net.rep(net.tokens(r[:1]), 3))
    print(f'1. pool scores equal the scores of the pyiqa class: max difference {float((a - b).abs().max()):.2e} (scores {np.round(a.tolist(), 4).tolist()})')
    print(f'2. anchored score of a reference against itself: max |q| {float(c.abs().max()):.2e}; repeated tokens give one score: {float((e - a[0]).abs().max()):.2e}')
    assert float((a - b).abs().max()) < 1e-5 and float(c.abs().max()) < 1e-5 and float((e - a[0]).abs().max()) < 1e-5
    model = Model('topiq', 2, 1, [1.5, 2.0])
    model.train()
    bn = [m.training for m in model.net.bb.modules() if isinstance(m, nn.BatchNorm2d)]
    n_bb = sum(p.numel() for n, p in model.named_parameters() if n.startswith('net.bb.') and p.requires_grad)
    n_hd = sum(p.numel() for n, p in model.named_parameters() if n.startswith('net.cfa.') and p.requires_grad)
    print(f'3. training mode: {len(bn)} batch-norm layers of the backbone, in training mode {sum(bn)}; trainable parameters backbone {n_bb / 1e6:.1f} M, rest {n_hd / 1e6:.1f} M')
    assert not any(bn) and all(n.startswith(('net.bb.', 'net.cfa.', 'judge.')) for n, _ in model.named_parameters())
    q = model.net.pool_scores(d, r, per, True)
    t = torch.randn(pools * per)
    ja, jb = model.judge(torch.tensor([0, 1]))
    loss_fn(q, t, ja, jb, torch.tensor([0.0, 1.0]), pools, per).backward()
    g = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    print(f'4. one backward pass with the split loss: parameters without a gradient {len(g)} {g[:4]}')
    w = PoolTOPIQ()
    same = all(torch.equal(x, y) for x, y in zip(w.cfa.score_linear.parameters(), net.cfa.score_linear.parameters()))
    print(f'5. without weights the comparison part is new (differs from the public weights): {not same}')
    assert not same
    print('SELFTEST TOPIQ PASSED')


def parse(argv):
    bad = [x for x in argv if not (x.startswith('--') and '=' in x and x[2:].split('=', 1)[0] in KNOWN)]
    assert not bad, f'not understood: {bad} (options are --name=value with name in {KNOWN})'
    o = dict(x[2:].split('=', 1) for x in argv)
    pairs = lambda s: {a.split(':')[0]: int(a.split(':')[1]) for a in s.split(',')} if s else {}
    lr = float(o.get('lr', 3e-4))
    cfg = dict(data=[tuple(a.split(':')) for a in o['data'].split(',')], loss=o.get('loss', 'split'), anchor=int(o.get('anchor', 1)),
               bb=o.get('bb', 'cnxt'), epochs=int(o.get('epochs', 6)), crop=int(o.get('crop', 256)), pools=int(o.get('pools', 2)),
               per=int(o.get('per', 4)), seed=int(o.get('seed', 0)), lr=lr, lr_bb=float(o.get('lr_bb', 3e-5)),
               lr_j=float(o.get('lr_j', 10 * lr)), wd=float(o.get('wd', 0.02)), holdout=pairs(o.get('holdout', '')), split=pairs(o.get('split', '')))
    if 'rows' in o:
        cfg.update(rows=o['rows'], level=int(o['level']))
    assert ('rows' in o) == ('level' in o), '--rows and --level belong together'
    names = [n for n, *_ in cfg['data']]
    assert all(len(x) == 2 and x[0] in LOADERS and x[1] in ('abs', 'rel') for x in cfg['data']) and len(set(names)) == len(names), '--data=db:abs|rel,...'
    assert cfg['loss'] in ('split', 'usual', 'within', 'rank', 'offset') and cfg['anchor'] in (0, 1)
    assert set(cfg['holdout']) | set(cfg['split']) <= set(names), 'hold-out or split of a database that is not in --data'
    assert not set(cfg['holdout']) & set(cfg['split']), 'a database has either a hold-out or a split'
    return cfg, o


if __name__ == '__main__':
    cmd = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(CKPT, exist_ok=True)
    if cmd == 'selftest':
        DEV = 'cpu'
        selftest_topiq() if sys.argv[2:] == ['topiq'] else selftest()
    elif cmd == 'adopt':  # public weights in the form of a training run, so that predict and score work on them
        tag, weights = sys.argv[2], sys.argv[3]
        assert weights in PUBLIC and not tag.startswith('dry-')
        files = [os.path.join(OUT, tag + '.json'), os.path.join(OUT, tag + '.npz'), os.path.join(CKPT, tag + '.pt')]
        assert not any(os.path.exists(f) for f in files), f'{tag} exists already'
        cfg = dict(data=PUBLIC[weights], loss='usual', anchor=0, bb='topiq', epochs=0, crop=0, pools=0, per=0, seed=0, lr=0.0, lr_bb=0.0, lr_j=0.0,
                   wd=0.0, holdout={}, split={}, public=weights, run=time.strftime('%Y%m%d-%H%M%S-') + os.urandom(3).hex())
        model = Model('topiq', 1, 0, weights=weights)
        torch.save(model.state_dict(), files[2])
        _, _, _, key, _, hd = gather(cfg['data'], {}, {})
        json.dump(dict(cfg, tag=tag, held=held_hash(key, hd), judge=dict(a=[0.0], b=[1.0]), time=time.strftime('%Y-%m-%d %H:%M:%S')), open(files[0], 'w'), indent=1)
        print(f'{tag}: public weights {weights} (trained by their authors on {PUBLIC[weights][0][0]}; no row of it is held out)', flush=True)
    elif cmd == 'train':
        cfg, o = parse(sys.argv[2:])
        tag = ('dry-' if DRY else '') + o.get('tag', tag_of(cfg))
        assert DRY or not tag.startswith('dry-'), 'the prefix dry- is kept for trial runs (POOLFR_DRY)'
        todo = [x for x in o.get('predict', '').split(',') if x]
        check_names(cfg, todo)
        files = [os.path.join(OUT, tag + '.json'), os.path.join(OUT, tag + '.npz'), os.path.join(CKPT, tag + '.pt')]
        if any(os.path.exists(f) for f in files):
            assert DRY or o.get('overwrite') == '1', f'{tag} exists already; use another --tag, or --overwrite=1 to replace it'
            for f in files + glob.glob(os.path.join(OUT, f'score_{tag}_*.json')):
                if os.path.exists(f):
                    os.remove(f)
        cfg['run'] = time.strftime('%Y%m%d-%H%M%S-') + os.urandom(3).hex()
        print(f'{tag} (run {cfg["run"]})', flush=True)
        if DEV == 'cuda' and 'MEM_FRACTION' in os.environ:
            torch.cuda.set_per_process_memory_fraction(float(os.environ['MEM_FRACTION']))
        state = os.path.join(CKPT, tag + '.resume')  # state after the last full epoch; removed when the run is complete
        model, info, held = train(cfg, state)
        torch.save(model.state_dict(), files[2])
        if os.path.exists(state):
            os.remove(state)
        json.dump(dict(cfg, tag=tag, **info, time=time.strftime('%Y-%m-%d %H:%M:%S')), open(files[0], 'w'), indent=1)
        print(f'  judgement: offsets {np.round(info["judge"]["a"], 3).tolist()}, scales {np.round(info["judge"]["b"], 3).tolist()}', flush=True)
        predict_dbs(model, cfg, todo, tag, held)
        print('POOLFR TRAIN FINISHED', flush=True)
    elif cmd == 'predict':
        tag, dbs = sys.argv[2], sys.argv[3].split(',')
        assert not DRY or tag.startswith('dry-'), 'POOLFR_DRY is set: a short prediction would replace the scores of a real run'
        cfg = json.load(open(os.path.join(OUT, tag + '.json')))
        cfg['data'] = [tuple(x) for x in cfg['data']]
        check_names(cfg, dbs)
        held = None
        if set(dbs) & {n for n, _ in cfg['data']}:  # the held-out rows are drawn again and compared with those of the training run
            items, _, db, key, _, hd = gather(cfg['data'], cfg['holdout'], cfg['split'])
            assert held_hash(key, hd) == cfg['held'], 'the held-out rows differ from those of the training run'
            held = dict(items=items, held=hd, db=db)
        model = Model(cfg['bb'], len(cfg['data']), cfg['anchor']).to(DEV)
        model.load_state_dict(torch.load(os.path.join(CKPT, tag + '.pt'), map_location=DEV))
        predict_dbs(model.eval(), cfg, dbs, tag, held)
        print('POOLFR PREDICT FINISHED', flush=True)
    elif cmd == 'score':
        score(sys.argv[2], sys.argv[3], '--final' in sys.argv)
