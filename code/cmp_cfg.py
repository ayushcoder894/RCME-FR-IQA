"""Compare full RCME configurations on the same splits: python cmp_cfg.py <db> <n_splits> <cfg1,cfg2,...>"""
import os
import sys
import json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from run_exp import load, splits, run_config, summary, OUT

VIEWS = {'hand': ('pix', 'col', 'err'), 'deep': ('dfr', 'nr', 'clip', 'dino'), 'fid': ('pix', 'dfr', 'col', 'err')}
CFGS = {
    'base': {},
    'views': dict(views=VIEWS),
    'mean': dict(fusion='mean'),
    'views_mean': dict(views=VIEWS, fusion='mean'),
}

if __name__ == '__main__':
    db, n = sys.argv[1], int(sys.argv[2])
    data = load(db)
    sp = splits(data, n)
    out = {}
    for c in sys.argv[3].split(','):
        res = run_config(data, sp, CFGS[c], with_heads=True)
        out[c] = dict(summary=summary(res), splits=[{k: v for k, v in r.items() if k not in ('pred', 'test_idx')} for r in res])
        s = out[c]['summary']
        best_head = np.mean([max(h['srocc'] for h in r['heads'].values()) for r in res])
        print(f'{db} {c:12s} SROCC mean {s["srocc_mean"]:.4f} PLCC mean {s["plcc_mean"]:.4f} | best single head per split (oracle) {best_head:.4f}', flush=True)
        json.dump(out, open(os.path.join(OUT, f'cmp_{db}.json'), 'w'), indent=1)
