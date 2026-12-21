"""Third feature pass: python extract_more.py <db1,db2,...> [limit]   -> results/features/<db>_more.pkl (row-aligned with <db>.pkl)

Groups
  mor : further FR metrics whose training data do not overlap any benchmark (ST-LPIPS and LPIPS-VGG+ : BAPPS; DeepDC and the
        steerable-pyramid VIF: no training; MS-SWD: colour-difference data), and the 512-d penultimate activations of the
        PIPAL-trained TOPIQ-FR (dense block)
  kad : models trained on KADID-10k (TOPIQ-FR, DISTS, WaDIQaM-FR) and the penultimate activations of that TOPIQ-FR. Only
        extracted for LIVE, CSIQ and TID2013, whose references do not occur in KADID-10k. Never available for KADID-10k.
"""
import os
import sys
import time
import glob
import pickle
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 2)))
LOADER_THREADS = int(os.environ.get('LOADER_THREADS', 2))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import LOADERS
import features as FT

ROOT = os.environ.get('RCME_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.environ.get('RCME_FEATURES', os.path.join(ROOT, 'results', 'features'))
MOR = {'mor_stlpips_vgg': 'stlpips-vgg', 'mor_lpips_vggp': 'lpips-vgg+', 'mor_deepdc': 'deepdc', 'mor_msswd': 'msswd', 'mor_vif_sp': 'vif'}
KAD = {'kad_dists': 'dists', 'kad_wadiqam': 'wadiqam_fr'}


class Topiq:
    """TOPIQ-FR score plus the input of its score MLP and that MLP's last hidden layer (256 + 256 values)."""

    def __init__(self, name):
        import pyiqa
        self.m = pyiqa.create_metric(name, device=FT.DEVICE, as_loss=False)
        self.buf = {}
        sl = self.m.net.score_linear
        sl.register_forward_pre_hook(lambda mod, inp: self.buf.__setitem__('in', inp[0].detach()))
        sl[-1].register_forward_pre_hook(lambda mod, inp: self.buf.__setitem__('hid', inp[0].detach()))

    def __call__(self, d, r):
        s = float(self.m(d, r).item())
        return s, torch.cat([self.buf['in'][0], self.buf['hid'][0]]).float().cpu().numpy()


def load_models(kad):
    import pyiqa
    mk = lambda n: pyiqa.create_metric(n, device=FT.DEVICE, as_loss=False)
    m = {k: mk(n) for k, n in {**MOR, **(KAD if kad else {})}.items()}
    return m, Topiq('topiq_fr-pipal'), Topiq('topiq_fr') if kad else None


@torch.no_grad()
def pair(d_img, r_img, models):
    m, tp, tk = models
    td, tr = FT.to_t(d_img), FT.to_t(r_img)
    s = {k: float(f(td, tr).item()) for k, f in m.items()}
    _, pen = tp(td, tr)
    dense = {'mor_topiqp': pen}
    if tk is not None:
        s['kad_topiq'], dense['kad_topiq'] = tk(td, tr)
    return s, dense


def main(name, models, limit=None):
    items = LOADERS[name]()[:limit]
    cdir = os.path.join(OUT, f'{name}_more_chunks')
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
        done[it['dist']] = new[it['dist']] = pair(d_img, r_img, models)
        if (i + 1) % 500 == 0 or i + 1 == len(todo):
            pickle.dump(new, open(os.path.join(cdir, f'{time.time():.0f}_{i + 1}.pkl'), 'wb'))
            new, el = {}, time.time() - t0
            print(f'  {i + 1}/{len(todo)}  {el / (i + 1):.3f}s/pair  eta {(len(todo) - i - 1) * el / (i + 1) / 60:.1f} min', flush=True)
    sn, dn = (sorted(done[items[0]['dist']][j]) for j in (0, 1))
    X = np.array([[done[it['dist']][0][k] for k in sn] for it in items], dtype=np.float64)
    D = {k: np.stack([done[it['dist']][1][k] for it in items]) for k in dn}
    assert np.isfinite(X).all() and all(np.isfinite(v).all() for v in D.values())
    if not limit:
        pickle.dump(dict(X=X, names=sn, dense=D, files=[os.path.basename(it['dist']) for it in items]),
                    open(os.path.join(OUT, f'{name}_more.pkl'), 'wb'))
    print('saved', name, X.shape, {k: v.shape for k, v in D.items()}, flush=True)


if __name__ == '__main__':
    lim = int(sys.argv[2]) if len(sys.argv) > 2 else None
    cur, models = None, None
    for name in sys.argv[1].split(','):
        kad = name != 'kadid10k'
        if kad != cur:
            models, cur = None, kad
            torch.cuda.empty_cache()
            models = load_models(kad)
        main(name, models, lim)
    print('MORE EXTRACTION FINISHED', flush=True)
