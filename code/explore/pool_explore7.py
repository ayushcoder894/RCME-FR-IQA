"""Exploration 7 (development data and numbers that were already scored). Three checks.
(1) Identity: on a database whose pool means are constant, pooled PLCC = within-pool PLCC x sqrt(1 - share of the prediction
    variance that lies between pools). Checked on the training references of split 0 of TID2013 and on the PIPAL training set.
(2) Level check on KADID-10k (development target of PIPAL-trained models) for the pilot networks of pool_pilot.py: do the
    predicted pool means follow the rated pool means?   python pool_explore7.py levels <variant> [...]
(3) Gap between the mean within-reference SROCC and the pooled SROCC, from results/exp/stage9/pool_transfer.json (E22b, scored once):
    the published PIPAL-trained TOPIQ feature against the heads trained on KADID-10k."""
import sys, json, pickle
import numpy as np
from scipy.stats import pearsonr, spearmanr
sys.path.insert(0, 'code')


def cen(v, g, lam=1.0):
    o = np.array(v, float)
    for u in np.unique(g):
        o[g == u] -= lam * o[g == u].mean()
    return o


def identity(name, p, y, g):
    pc, yc = cen(p, g), cen(y, g)
    share = 1 - pc.var() / np.var(p)
    rw = pearsonr(pc, yc)[0]
    print(f'  {name:22s} pooled PLCC {pearsonr(p, y)[0]:+.4f} | within PLCC {rw:+.4f} x sqrt(1 - {share:.3f}) = {rw * np.sqrt(1 - share):+.4f} | pooled SROCC {spearmanr(p, y)[0]:+.4f}, pool mode {spearmanr(pc, y)[0]:+.4f}')


if len(sys.argv) > 1 and sys.argv[1] == 'levels':
    from datasets import LOADERS
    K = LOADERS['kadid10k'](); y = np.array([i['score'] for i in K], float); g = np.array([i['ref_id'] for i in K]); ug = np.unique(g)
    ym = np.array([y[g == u].mean() for u in ug])
    for v in sys.argv[2:]:
        p = np.load(f'results/exp/stage9/pool_pilot_{v}_e2_s0.npz')['kadid10k']
        pm = np.array([p[g == u].mean() for u in ug])
        print(f'{v}: pair {spearmanr(p, y)[0]:.4f}, pool mode {spearmanr(cen(p, g), y)[0]:.4f}, within {np.mean([spearmanr(p[g == u], y[g == u])[0] for u in ug]):.4f};'
              f' SD of pool means / SD of all {pm.std() / p.std():.3f} (ratings {ym.std() / y.std():.3f}); predicted against rated pool means: Pearson {pearsonr(pm, ym)[0]:+.3f}, Spearman {spearmanr(pm, ym)[0]:+.3f}')
        print('   pool mean removed with weight 0, .25, .5, .75, 1:', ' '.join(f'{spearmanr(cen(p, g, l), y)[0]:.4f}' for l in (0, .25, .5, .75, 1)))
    sys.exit()

from run_exp import load, splits
d = load('tid2013'); tr = splits(d, 10)[0][0]
y, g = np.asarray(d['y'], float)[tr], np.asarray(d['groups'])[tr]
print('(1) TID2013, training references of split 0')
identity('FF-TabPFN inner folds', np.load('results/exp/preds_net/tid2013_tabpfn-base_s0.npz')['oof'], y, g)
for n in ('pix_psnr', 'pix_ssim', 'pix_fsim', 'pix_mdsi', 'pix_haarpsi', 'pix_vsi', 'dfr_lpips_alex'):
    identity(n, np.nan_to_num(np.asarray(d['X'], float)[tr][:, list(d['names']).index(n)]), y, g)
P = pickle.load(open('results/features/pipal.pkl', 'rb')); y, g = np.asarray(P['y'], float), np.asarray(P['groups'])
print('(1) PIPAL training set')
for n in ('pix_psnr', 'pix_ssim', 'pix_fsim', 'pix_mdsi', 'pix_haarpsi', 'dfr_lpips_alex', 'dfr_pieapp'):
    identity(n, np.nan_to_num(np.asarray(P['X'], float)[:, list(P['names']).index(n)]), y, g)
J = json.load(open('results/exp/stage9/pool_transfer.json'))
print('(3) mean within-reference SROCC minus pooled SROCC in pair mode (E22b numbers)')
for db in ('live', 'csiq', 'tid2013'):
    f, h = J[db]['features']['dfr_topiq_pipal'], J[db]['heads']
    print(f'  {db:8s} TOPIQ trained on PIPAL: within {f["within"]:.4f}, pooled {f["pair"]:.4f}, gap {f["within"] - f["pair"]:+.4f} | heads trained on KADID-10k: gap '
          + ', '.join(f'{h[k]["within"] - h[k]["pair"]:+.4f}' for k in h))
