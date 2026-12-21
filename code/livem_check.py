"""python code/livem_check.py (GPU; needs the checkpoints of fr_nets.py, which are not shipped). Cross-database rule, second condition (design_freeze.md, amendment of 2026-12-22 00:40): equal-weight mean of the KADID-10k networks with saved
checkpoints on LIVE Multiply Distorted, without and with the 4-epoch ConvNeXt-T. Inference only; prints LIVE Multiply Distorted metrics only.
Each network's score is the mean of its three fold networks (as for the other targets) and is standardised with its KADID-10k out-of-fold statistics."""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import LOADERS
from run_exp import metrics, OUT
import net_head as N
import fr_nets as M

items = LOADERS['livem']()
y = np.array([i['score'] for i in items])
pairs = N.Pairs(items)
P = {}
for tag, name in (('cnxt-e6-c320', 'cnxt'), ('dinos-e6-c320', 'dinos'), ('cnxt-e4-c320', 'cnxt')):
    s = []
    for k in range(3):
        c = torch.load(os.path.join(os.environ.get('FR_CKPT', os.path.join(N.ROOT, '.work', 'ckpt')), f'fr-{tag}_{k}.pt'), map_location='cpu', weights_only=False)
        net = M.FRNet(name).to(N.DEV)
        net.load_state_dict(c['state'])
        s.append(M.predict((net, c['mu'], c['sd']), pairs, np.arange(len(items)))[0])
        del net; torch.cuda.empty_cache()
    ref = np.load(os.path.join(OUT, 'cross_heads', f'fr-{tag}.npz'))['oof']
    P[tag] = (np.mean(s, 0) - ref.mean()) / ref.std()
    m = metrics(P[tag], y, mapped=True)
    print(f'{tag} alone on LIVE-MD: {m["srocc"]:.4f}/{m["plcc"]:.4f}', flush=True)
for lab, tags in (('without 4-epoch ConvNeXt-T', ['cnxt-e6-c320', 'dinos-e6-c320']), ('with 4-epoch ConvNeXt-T', ['cnxt-e6-c320', 'dinos-e6-c320', 'cnxt-e4-c320'])):
    m = metrics(np.mean([P[t] for t in tags], 0), y, mapped=True)
    print(f'network mean {lab}: LIVE-MD SROCC {m["srocc"]:.5f} PLCC {m["plcc"]:.5f}', flush=True)
