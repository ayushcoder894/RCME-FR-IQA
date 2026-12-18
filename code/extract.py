"""Extract and cache features: python extract.py <db1,db2,...> [limit] [--shard=k/n]"""
import os
import sys
import time
import pickle
import random
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 4)))  # keep the laptop responsive
LOADER_THREADS = int(os.environ.get('LOADER_THREADS', 2))
sys.path.insert(0, os.path.dirname(__file__))
from datasets import LOADERS
import features as FT

ROOT = os.environ.get('RCME_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
OUT = os.environ.get('RCME_FEATURES', os.path.join(ROOT, 'results', 'features'))
os.makedirs(OUT, exist_ok=True)


def main(name, limit=None, shard=None, m=None):
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    all_items = LOADERS[name]()
    if limit:
        all_items = all_items[:limit]
    items = all_items
    if shard:
        k, n = shard
        refs = sorted({it['ref_id'] for it in all_items})
        mine = set(refs[k::n])  # shard by reference so reference features are computed once
        items = [it for it in all_items if it['ref_id'] in mine]
    print(name, len(items), 'pairs,', len({it['ref_id'] for it in items}), 'references', flush=True)
    import glob
    cdir = os.path.join(OUT, f'{name}_chunks')
    os.makedirs(cdir, exist_ok=True)
    done = {}
    for f in glob.glob(os.path.join(cdir, '*.pkl')):
        done.update(pickle.load(open(f, 'rb')))
    tag_shard = f's{shard[0]}of{shard[1]}' if shard else 'all'
    new = {}
    m = m or FT.load_models()
    ref_cache = {}
    pool = ThreadPoolExecutor(LOADER_THREADS)
    todo = [it for it in items if it['dist'] not in done]
    futs = [pool.submit(lambda it=it: (FT.load_rgb(it['dist']), FT.load_rgb(it['ref']))) for it in todo[:8]]
    t0 = time.time()
    for i, it in enumerate(todo):
        if i + 8 < len(todo):
            nxt = todo[i + 8]
            futs.append(pool.submit(lambda it=nxt: (FT.load_rgb(it['dist']), FT.load_rgb(it['ref']))))
        d_img, r_img = futs[i].result()
        futs[i] = None
        if r_img.size != d_img.size:
            r_img = r_img.resize(d_img.size)
        if it['ref'] not in ref_cache:
            ref_cache[it['ref']] = FT.reference_side(r_img, m)
        dside = FT.reference_side(d_img, m)
        s, dense = FT.pair_features(d_img, r_img, ref_cache[it['ref']], dside, m)
        done[it['dist']] = (s, dense)
        new[it['dist']] = (s, dense)
        if (i + 1) % 250 == 0 or i + 1 == len(todo):
            pickle.dump(new, open(os.path.join(cdir, f'{tag_shard}_{time.time():.0f}_{i + 1}.pkl'), 'wb'))
            new = {}
            el = time.time() - t0
            print(f'  {i + 1}/{len(todo)}  {el / (i + 1):.3f}s/pair  eta {(len(todo) - i - 1) * el / (i + 1) / 60:.1f} min', flush=True)
    if shard:
        print('shard done', flush=True)
        return m
    items = all_items
    # assemble
    snames = sorted(done[items[0]['dist']][0].keys())
    dnames = sorted(done[items[0]['dist']][1].keys())
    X = np.array([[done[it['dist']][0][k] for k in snames] for it in items], dtype=np.float64)
    D = {k: np.stack([done[it['dist']][1][k] for it in items]) for k in dnames}
    res = dict(X=X, names=snames, dense=D, y=np.array([it['score'] for it in items]),
               groups=np.array([it['ref_id'] for it in items]), dtype=np.array([it['dtype'] for it in items]),
               files=[os.path.basename(it['dist']) for it in items])
    tag = f'{name}_{limit}' if limit else name
    pickle.dump(res, open(os.path.join(OUT, f'{tag}.pkl'), 'wb'))
    print('saved', tag, X.shape, {k: v.shape for k, v in D.items()}, f'{time.time() - t0:.0f}s', flush=True)
    return m


if __name__ == '__main__':
    args = [a for a in sys.argv[2:] if not a.startswith('--shard')]
    sh = [a.split('=')[1] for a in sys.argv[2:] if a.startswith('--shard')]
    shard = tuple(int(x) for x in sh[0].split('/')) if sh else None
    t = time.time()
    models = FT.load_models()
    print(f'models loaded in {time.time() - t:.0f}s', flush=True)
    for name in sys.argv[1].split(','):
        main(name, int(args[0]) if args else None, shard, models)
    print('EXTRACTION FINISHED', flush=True)
