"""Extract the 'vis' group (CPU only): python extract_vis.py <db1,db2,...> [workers]
Saves results/features/<db>_vis.pkl, row-aligned with <db>.pkl."""
import os
import sys
import time
import pickle
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get('RCME_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
OUT = os.environ.get('RCME_FEATURES', os.path.join(ROOT, 'results', 'features'))


def work(it):
    from PIL import Image  # no torch in the workers: keeps their memory small
    from features_vis import vis_features
    d, r = Image.open(it['dist']).convert('RGB'), Image.open(it['ref']).convert('RGB')
    if r.size != d.size:
        r = r.resize(d.size)
    return vis_features(d, r)


if __name__ == '__main__':
    from datasets import LOADERS
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    with Pool(nw) as pool:
        for name in sys.argv[1].split(','):
            items = LOADERS[name]()
            t0 = time.time()
            res = pool.map(work, items, chunksize=16)
            names = sorted(res[0].keys())
            X = np.array([[r[k] for k in names] for r in res], dtype=np.float64)
            assert np.isfinite(X).all()
            pickle.dump(dict(X=X, names=names, dense={}, files=[os.path.basename(it['dist']) for it in items]),
                        open(os.path.join(OUT, f'{name}_vis.pkl'), 'wb'))
            print('saved', name, X.shape, f'{time.time() - t0:.0f}s', flush=True)
    print('VIS EXTRACTION FINISHED', flush=True)
