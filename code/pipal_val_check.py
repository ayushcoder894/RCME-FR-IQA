"""E22a (design record, entry of 2026-12-23 on pool-relative ratings): the PIPAL validation file.
python code/pipal_val_check.py        (CPU, about a minute)

(1) Which challenge version are the 1,000 images of data/PIPAL/Val_Dist? Decided with the pooled SROCC of PSNR and SSIM only.
(2) Are the validation ratings relative to the pool of the released images? Ratio of the SD of the per-reference mean rating to the
    SD of all ratings (ratings only).
(3) PSNR and SSIM in pool mode (pool mean removed; pool z-score). No other metric or model is scored here.
Output: results/exp/stage9/pipal_val_check.json (it holds no rating)."""
import os
import sys
import json
import numpy as np

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from PIL import Image
from scipy.stats import spearmanr, pearsonr
from skimage.metrics import structural_similarity as sk_ssim
from run_exp import OUT
from datasets import DATA

PUBLISHED = {'NTIRE 2021 validation': dict(psnr=0.255, ssim=0.340), 'NTIRE 2022 validation': dict(psnr=0.234, ssim=0.319)}

if __name__ == '__main__':
    import piq
    import torchvision.transforms.functional as TF
    root = os.path.join(DATA, 'PIPAL')
    rows = [l.split(',') for l in open(os.path.join(root, 'val_label.txt')).read().strip().splitlines()]
    names, y = [r[0].strip() for r in rows], np.array([float(r[1]) for r in rows])
    g = np.array([n.split('_')[0] for n in names])
    refs = {}
    psnr, ssim = [], []
    torch.set_num_threads(2)
    for n, r in zip(names, g):
        if r not in refs:
            refs[r] = Image.open(os.path.join(root, 'Val_Ref', r + '.bmp')).convert('RGB')
        d_img, r_img = Image.open(os.path.join(root, 'Val_Dist', n)).convert('RGB'), refs[r]
        with torch.no_grad():
            psnr.append(float(piq.psnr(TF.to_tensor(d_img).unsqueeze(0), TF.to_tensor(r_img).unsqueeze(0), data_range=1.0).item()))
        ssim.append(float(sk_ssim(np.asarray(d_img.convert('L'), dtype=np.float64), np.asarray(r_img.convert('L'), dtype=np.float64), data_range=255)))
    M = dict(psnr=np.array(psnr), ssim=np.array(ssim))
    ug = np.unique(g)

    def pool(p, mode):
        q = p.copy()
        for u in ug:
            m = g == u
            q[m] = q[m] - q[m].mean() if mode == 'centre' else (q[m] - q[m].mean()) / (q[m].std() + 1e-12)
        return q

    gm = np.array([y[g == u].mean() for u in ug])
    res = dict(images=len(y), references=len(ug), images_per_reference=sorted(set(int((g == u).sum()) for u in ug)),
               distortion_codes=sorted(set(n.split('_')[1] for n in names)),
               ratio_sd_reference_means_to_sd_all=float(gm.std() / y.std()), metrics={})
    for k, v in M.items():
        res['metrics'][k] = dict(pair_srocc=float(spearmanr(v, y)[0]), pair_plcc=float(pearsonr(v, y)[0]),
                                 centre_srocc=float(spearmanr(pool(v, 'centre'), y)[0]), z_srocc=float(spearmanr(pool(v, 'z'), y)[0]),
                                 within_reference_srocc=float(np.mean([spearmanr(v[g == u], y[g == u])[0] for u in ug])))
    dist = {ver: sum(abs(res['metrics'][k]['pair_srocc'] - p[k]) for k in p) for ver, p in PUBLISHED.items()}
    a, b = sorted(dist, key=dist.get)
    res['version_distance'] = dist
    res['version'] = a if dist[b] - dist[a] >= 0.010 else 'undecided'
    res['pool_relative_among_released_images'] = bool(res['ratio_sd_reference_means_to_sd_all'] < 0.05)
    os.makedirs(os.path.join(OUT, 'stage9'), exist_ok=True)
    json.dump(res, open(os.path.join(OUT, 'stage9', 'pipal_val_check.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))
    print('PIPAL VAL CHECK FINISHED')
