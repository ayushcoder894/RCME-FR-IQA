"""Fusion-rule ablation from saved per-split predictions (no refitting):
python refuse.py <db1,db2,...>
For each split, the same fitted heads are combined with different rules whose weights are
estimated on the reference-disjoint inner OOF predictions only; the test split is used once.
The heads are the 17 tabular heads (results/exp/preds) and the TabPFN, TabICL and embedding heads (results/exp/preds_net).
'no embeddings' removes the embedding head and the embedding features of TabPFN. 'no KADID-10k features' also removes the group kad from
TabPFN and TabICL, i.e. it uses no auxiliary training data. KADID-10k itself never uses either."""
import os
import sys
import glob
import json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from run_exp import metrics, OUT
from model import RCME

RULES = ['bagged greedy (RCME)', 'greedy', 'SLSQP (bounded)', 'uniform', 'best single head (OOF)', 'bagged greedy, no view heads',
         'bagged greedy, no RankMLP', 'bagged greedy, no TabPFN', 'bagged greedy, no TabICL', 'no embeddings', 'no KADID-10k features',
         'tabular heads only', 'TabPFN only']
AUX = ('no embeddings', 'no KADID-10k features')  # rows with other inputs, only where auxiliary data are used


def heads(db, rule):
    """Files of the pre-trained and embedding heads for one row of the table."""
    if db == 'kadid10k':
        return {'TabPFN': 'tabpfn-base', 'TabICL': 'tabicl-base'}
    if rule == 'no KADID-10k features':
        return {'TabPFN': 'tabpfn-base', 'TabICL': 'tabicl-base'}
    if rule == 'no embeddings':
        return {'TabPFN': 'tabpfn-kad', 'TabICL': 'tabicl-kad'}
    return {'TabPFN': 'tabpfn-kad-emb3p16', 'TabICL': 'tabicl-kad', 'Embedding SVR': 'emb-cnxt3'}


def weights(rule, oof, y, g, names, seed):
    m = RCME(seed=seed)
    noview = np.array([':' not in n for n in names])
    K = len(names)
    if rule == 'bagged greedy (RCME)' or rule in AUX:
        return m._bagged_greedy_weights(oof, y, g)
    if rule == 'greedy':
        return m._greedy_weights(oof, y)
    if rule == 'SLSQP (bounded)':
        return m._opt_weights(oof, y)
    if rule == 'uniform':
        return np.ones(K) / K
    if rule == 'tabular heads only':
        w = np.zeros(K)
        w[:17] = m._bagged_greedy_weights(oof[:, :17], y, g)
        return w
    if rule == 'best single head (OOF)':
        sc = [0.6 * metrics(oof[:, j], y)['srocc'] + 0.4 * metrics(oof[:, j], y)['plcc'] for j in range(K)]
        return np.eye(K)[int(np.argmax(sc))]
    if rule == 'bagged greedy, no view heads':
        w = np.zeros(K)
        w[noview] = m._bagged_greedy_weights(oof[:, noview], y, g)
        return w
    if rule == 'TabPFN only':
        return np.array([float(n == 'TabPFN') for n in names])
    if rule.startswith('bagged greedy, no '):  # one head
        keep = np.array([n != rule.split()[-1] for n in names])
        w = np.zeros(K)
        w[keep] = m._bagged_greedy_weights(oof[:, keep], y, g)
        return w
    raise KeyError(rule)


if __name__ == '__main__':
    out = {}
    for db in sys.argv[1].split(','):
        files = sorted(glob.glob(os.path.join(OUT, 'preds', f'intra_{db}_s*.npz')), key=lambda f: int(f.split('_s')[-1][:-4]))
        res = {r: [] for r in RULES}
        for f in files:
            z = np.load(f)
            seed = int(f.split('_s')[-1][:-4])
            assert len(z['names']) == 17
            for r in RULES:
                if db == 'kadid10k' and r in AUX:
                    continue
                H = heads(db, r)
                q = [np.load(os.path.join(OUT, 'preds_net', f'{db}_{t}_s{seed}.npz')) for t in H.values()]
                assert all(np.array_equal(v['te'], z['te']) and np.isfinite(v['pte']).all() for v in q)
                names = [str(n) for n in z['names']] + list(H)
                oof, P = np.column_stack([z['oof']] + [v['oof'] for v in q]), np.column_stack([z['P']] + [v['pte'] for v in q])
                Pz = (P - oof.mean(0)) / (oof.std(0) + 1e-8)
                res[r].append(metrics(Pz @ weights(r, oof, z['ytr'], z['gtr'], names, seed), z['yte'], mapped=True))
        out[db] = {r: dict(srocc=float(np.mean([x['srocc'] for x in v])), plcc=float(np.mean([x['plcc'] for x in v])), n=len(v))
                   for r, v in res.items() if v}
        for r, v in out[db].items():
            print(f'{db:9s} {r:30s} SROCC {v["srocc"]:.4f} PLCC {v["plcc"]:.4f} (n={v["n"]})', flush=True)
    path = os.path.join(OUT, 'fusion_ablation.json')
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(out)
    json.dump(old, open(path, 'w'), indent=1)
