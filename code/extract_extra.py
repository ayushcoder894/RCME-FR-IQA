"""Extract the extra feature groups: python extract_extra.py <db1,db2,...> [limit] [--ahiq]
Saves results/features/<db>_extra.pkl with the same row order as <db>.pkl."""
import os
import sys
import time
import glob
import pickle
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import cv2

torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 4)))  # keep the laptop responsive
cv2.setNumThreads(2)
LOADER_THREADS = int(os.environ.get('LOADER_THREADS', 2))
sys.path.insert(0, os.path.dirname(__file__))
from datasets import LOADERS
import features as FT
import features_extra as FE

ROOT = os.environ.get('RCME_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
OUT = os.environ.get('RCME_FEATURES', os.path.join(ROOT, 'results', 'features'))


def main(name, m, limit=None):
    items = LOADERS[name]()
    if limit:
        items = items[:limit]
    cdir = os.path.join(OUT, f'{name}_extra_chunks')
    os.makedirs(cdir, exist_ok=True)
    done = {}
    for f in glob.glob(os.path.join(cdir, '*.pkl')):
        done.update(pickle.load(open(f, 'rb')))
    todo = [it for it in items if it['dist'] not in done]
    print(name, len(items), 'pairs,', len(todo), 'to do', flush=True)
    pool = ThreadPoolExecutor(LOADER_THREADS)
    load = lambda it: (FT.load_rgb(it['dist']), FT.load_rgb(it['ref']))
    futs = [pool.submit(load, it) for it in todo[:8]]
    new, t0 = {}, time.time()
    for i, it in enumerate(todo):
        if i + 8 < len(todo):
            futs.append(pool.submit(load, todo[i + 8]))
        d_img, r_img = futs[i].result()
        futs[i] = None
        if r_img.size != d_img.size:
            r_img = r_img.resize(d_img.size)
        s, dense = FE.extra_pair_features(d_img, r_img, m)
        done[it['dist']] = new[it['dist']] = (s, dense)
        if (i + 1) % 500 == 0 or i + 1 == len(todo):
            pickle.dump(new, open(os.path.join(cdir, f'{time.time():.0f}_{i + 1}.pkl'), 'wb'))
            new = {}
            el = time.time() - t0
            print(f'  {i + 1}/{len(todo)}  {el / (i + 1):.3f}s/pair  eta {(len(todo) - i - 1) * el / (i + 1) / 60:.1f} min', flush=True)
    snames = sorted(done[items[0]['dist']][0].keys())
    dnames = sorted(done[items[0]['dist']][1].keys())
    X = np.array([[done[it['dist']][0][k] for k in snames] for it in items], dtype=np.float64)
    D = {k: np.stack([done[it['dist']][1][k] for it in items]) for k in dnames}
    res = dict(X=X, names=snames, dense=D, files=[os.path.basename(it['dist']) for it in items])
    tag = f'{name}_{limit}' if limit else name
    pickle.dump(res, open(os.path.join(OUT, f'{tag}_extra.pkl'), 'wb'))
    print('saved', tag, X.shape, {k: v.shape for k, v in D.items()}, flush=True)


if __name__ == '__main__':
    args = [a for a in sys.argv[2:] if not a.startswith('--')]
    m = FE.load_extra_models(with_ahiq='--ahiq' in sys.argv)
    for name in sys.argv[1].split(','):
        main(name, m, int(args[0]) if args else None)
    print('EXTRA EXTRACTION FINISHED', flush=True)
