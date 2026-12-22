"""Build LaTeX tables and figures for the paper from results/exp/*.json."""
import os
import json
import numpy as np

ROOT = os.environ.get('RCME_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
FEAT = os.environ.get('RCME_FEATURES', os.path.join(ROOT, 'results', 'features'))
EXP = os.path.join(ROOT, 'results', 'exp')
LAB = os.path.join(ROOT, 'results', 'labels')
TAB = os.environ.get('RCME_TABLES', os.path.join(ROOT, 'paper', 'tables'))
FIG = os.environ.get('RCME_FIGURES', os.path.join(ROOT, 'paper', 'figures'))
for _d in (TAB, FIG, LAB):
    os.makedirs(_d, exist_ok=True)
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
DS = ['live', 'csiq', 'tid2013', 'kadid10k']
DSN = {'live': 'LIVE', 'csiq': 'CSIQ', 'tid2013': 'TID2013', 'kadid10k': 'KADID-10k'}


def J(name):
    p = os.path.join(EXP, name)
    return json.load(open(p)) if os.path.exists(p) else None


def final(d, kind='intranet'):
    """Results of the final model (stack_net.py --final); None while a database is incomplete, never older results."""
    r = J(f'{kind}_{d}.json')
    return r if r and r['summary']['n'] == 10 else None


def labels(d):
    """Scores, distortion types, reference groups and file names of database d. Read from the small
    results/labels/<d>.npz shipped with the repository; created from the feature cache if missing."""
    f = os.path.join(LAB, f'{d}.npz')
    if not os.path.exists(f):
        import pickle
        p = pickle.load(open(os.path.join(FEAT, f'{d}.pkl'), 'rb'))
        np.savez_compressed(f, y=p['y'], dtype=np.asarray(p['dtype']).astype(str),
                            groups=np.asarray(p['groups']), files=np.asarray(p['files']).astype(str))
    z = np.load(f, allow_pickle=False)
    return {k: z[k] for k in z.files}


def fmt(v, bold=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '--'
    s = f'{v:.3f}'
    return f'\\textbf{{{s}}}' if bold else s


def same(a, b):
    # bold whatever prints the same as the best value, so equal-looking cells are treated alike
    return a is not None and b is not None and f'{a:.3f}' == f'{b:.3f}'


# ------------------------------------------------------------------ Table: intra-database comparison
# Learned FR-IQA numbers (PLCC, SRCC) as reported in the original papers / TOPIQ Table II.
# The recent ones train on 60 % of the references (6:2:2 train/validation/test), YOTO on 80 % (FR-only model, Table II). JSPL: CVPR 2022, Table 5. BPCLIP: ICME
# 2025, Table II. UniDASTN: ACM TOMM 2023, Table 2 (80/20 by reference, five repeats; double dagger). BiRQA: ICML 2026 (PMLR 306), Table 6; its KADID-10k figure (section mark) is from its ablation, Table 4.
PUBLISHED = {
    'WaDIQaM-FR~\\cite{bosse2018wadiqam}': {'live': (0.980, 0.970), 'csiq': (None, None), 'tid2013': (0.946, 0.940)},
    'DeepQA~\\cite{kim2017deepqa}': {'live': (0.982, 0.981), 'csiq': (0.965, 0.961), 'tid2013': (0.947, 0.939)},
    'PieAPP~\\cite{prashnani2018pieapp}': {'live': (0.986, 0.977), 'csiq': (0.975, 0.973), 'tid2013': (0.946, 0.945)},
    'LPIPS-VGG~\\cite{zhang2018lpips}': {'live': (0.978, 0.972), 'csiq': (0.970, 0.967), 'tid2013': (0.944, 0.936)},
    'DISTS~\\cite{ding2022dists}': {'live': (0.980, 0.975), 'csiq': (0.973, 0.965), 'tid2013': (0.947, 0.943)},
    'JND-SalCAR~\\cite{seo2021jndsalcar}': {'live': (0.987, 0.984), 'csiq': (0.977, 0.976), 'tid2013': (0.956, 0.949), 'kadid10k': (0.960, 0.959)},
    'AHIQ~\\cite{lao2022ahiq}': {'live': (0.989, 0.984), 'csiq': (0.978, 0.975), 'tid2013': (0.968, 0.962)},
    'UniDASTN$^\\ddagger$~\\cite{tang2023unidastn}': {'live': (0.989, 0.987), 'csiq': (0.987, 0.983), 'tid2013': (0.977, 0.974)},
    'JSPL~\\cite{cao2022jspl}': {'live': (0.983, 0.980), 'csiq': (0.970, 0.977), 'tid2013': (0.949, 0.940), 'kadid10k': (0.963, 0.961)},
    'TOPIQ~\\cite{chen2024topiq}': {'live': (0.984, 0.984), 'csiq': (0.980, 0.978), 'tid2013': (0.958, 0.954)},
    'YOTO~\\cite{yun2026yoto}': {'live': (0.989, 0.988), 'csiq': (0.979, 0.979), 'tid2013': (0.965, 0.963), 'kadid10k': (0.950, 0.943)},
    'BPCLIP~\\cite{song2025bpclip}': {'live': (0.985, 0.985), 'csiq': (0.982, 0.982), 'tid2013': (0.969, 0.967), 'kadid10k': (0.964, 0.963)},
    'BiRQA$^\\S$~\\cite{gushchin2026birqa}': {'live': (0.989, 0.988), 'csiq': (0.981, 0.979), 'tid2013': (0.964, 0.959), 'kadid10k': (0.938, 0.942)},
}
PREPRINTS = {  # arXiv preprints (no peer-reviewed version found), (PLCC, SRCC)
    # MR-IQA: 80/20 reference-disjoint, 10 splits, as ours (ddagger).
    # MQAF-R: VGG16 variant (its ResNet-50 variant: TID2013 0.964/0.966, KADID-10k 0.964/0.963).
    'VTAMIQ~\\cite{chubarau2021vtamiq}': {'live': (0.984, 0.982), 'csiq': (0.982, 0.979), 'tid2013': (0.954, 0.950), 'kadid10k': (0.964, 0.963)},
    'MR-IQA$^\\ddagger$~\\cite{xiao2023mriqa}': {'live': (0.980, 0.977), 'csiq': (0.952, 0.947), 'tid2013': (0.930, 0.912), 'kadid10k': (0.955, 0.952)},
    'MQAF-R~\\cite{lan2026mqaf}': {'live': (0.988, 0.983), 'csiq': (0.978, 0.978), 'tid2013': (0.965, 0.964), 'kadid10k': (0.966, 0.965)},
}
STAT = 'mean'  # published methods report the mean over splits
ZS = [('pix_psnr', 'PSNR'), ('pix_ssim', 'SSIM~\\cite{wang2004ssim}'), ('pix_ms_ssim', 'MS-SSIM~\\cite{wang2003msssim}'),
      ('pix_vif', 'VIF~\\cite{sheikh2006vif}'), ('pix_fsim', 'FSIMc~\\cite{zhang2011fsim}'), ('pix_gmsd', 'GMSD~\\cite{xue2014gmsd}'),
      ('pix_vsi', 'VSI~\\cite{zhang2014vsi}'), ('pix_haarpsi', 'HaarPSI~\\cite{reisenhofer2018haarpsi}'),
      ('pix_nlpd', 'NLPD~\\cite{laparra2016nlpd}'), ('pix_dss', 'DSS~\\cite{balanov2015dss}'),
      ('dfr_lpips_vgg', 'LPIPS-VGG$^\\dagger$~\\cite{zhang2018lpips}'), ('dfr_pieapp', 'PieAPP$^\\dagger$~\\cite{prashnani2018pieapp}'),
      ('dfr_topiq_pipal', 'TOPIQ-FR (PIPAL)$^\\dagger$~\\cite{chen2024topiq}'), ('clip_clipH_cos', 'CLIP ViT-L/14 cosine'),
      ('dino_p224_mean', 'DINOv2 mean patch sim.')]


def table_intra():
    zs = {d: J(f'zeroshot_{d}.json') for d in DS}
    intra = {d: final(d) for d in DS}
    L = [r'\begin{tabularx}{\fulllength}{lCCCCCCCC}', r'\toprule',
         r'\multirow{2}{*}{\textbf{Method}} & \multicolumn{2}{c}{\textbf{LIVE}} & \multicolumn{2}{c}{\textbf{CSIQ}} & \multicolumn{2}{c}{\textbf{TID2013}} & \multicolumn{2}{c}{\textbf{KADID-10k}} \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}',
         r' & SROCC & PLCC & SROCC & PLCC & SROCC & PLCC & SROCC & PLCC \\', r'\midrule',
         r'\multicolumn{9}{l}{\emph{(a) Training-free or pre-trained metrics, whole database (computed in this work)}} \\']
    for key, label in ZS:
        row = [label]
        for d in DS:
            r = (zs[d] or {}).get(key)
            row += [fmt(r['srocc']) if r else '--', fmt(r['plcc']) if r else '--']
        L.append(' & '.join(row) + r' \\')
    # learned rows: (label, [srocc/plcc per db]) -> bold the best (peer-reviewed + ours) per column
    pub = [(lab, sum([[v[d][1], v[d][0]] if d in v and v[d][0] is not None else [None, None] for d in DS], []))
           for lab, v in PUBLISHED.items()]
    pre = [(lab, sum([[v[d][1], v[d][0]] if d in v else [None, None] for d in DS], [])) for lab, v in PREPRINTS.items()]
    ours = sum([[(intra[d] or {}).get('summary', {}).get(f'srocc_{STAT}'),
                 (intra[d] or {}).get('summary', {}).get(f'plcc_{STAT}')] for d in DS], [])
    fs = final('kadid10k', 'intranet_fs')  # variant with a network trained inside every split (KADID-10k only, stack_net.py --out=intranet_fs_kadid10k)
    ours_fs = [None] * 6 + ([fs['summary'][f'srocc_{STAT}'], fs['summary'][f'plcc_{STAT}']] if fs else [None, None])
    rows_all = pub + [('ours', ours), ('ours_fs', ours_fs)]  # bold = best among peer-reviewed methods and ours
    best = [max([r[1][j] for r in rows_all if r[1][j] is not None] or [None]) for j in range(8)]
    fm = lambda vals: [fmt(v, same(v, best[j])) for j, v in enumerate(vals)]
    L += [r'\midrule', r'\multicolumn{9}{l}{\emph{(b) Learned FR-IQA trained on each database (as reported)}} \\']
    for lab, vals in pub:
        L.append(' & '.join([lab] + fm(vals)) + r' \\')
    if pre:
        L += [r'\midrule', r'\multicolumn{9}{l}{\emph{(c) arXiv preprints (as reported)}} \\']
        for lab, vals in pre:
            L.append(' & '.join([lab] + [fmt(v) for v in vals]) + r' \\')
    L += [r'\midrule', r'\multicolumn{9}{l}{\emph{(d) Ours, mean of 10 reference-disjoint 80/20 splits}} \\']
    L.append(' & '.join(['\\textbf{RCME (ours)}'] + fm(ours)) + r' \\')
    row = ['\\quad $\\pm$ std']
    for d in DS:
        s = (intra[d] or {}).get('summary')
        row += [f"$\\pm${s['srocc_std']:.3f}" if s else '--', f"$\\pm${s['plcc_std']:.3f}" if s else '--']
    L.append(' & '.join(row) + r' \\')
    if fs:
        L.append(' & '.join(['RCME + network trained on each split$^\\P$'] + fm(ours_fs)) + r' \\')
    fa = J('fusion_ablation.json') or {}
    row = ['RCME, no auxiliary data']  # KADID-10k never uses auxiliary data, so its value is that of the full model
    for j, d in enumerate(DS):
        q = (fa.get(d) or {}).get('no KADID-10k features')
        row += [fmt(ours[2 * j]), fmt(ours[2 * j + 1])] if d == 'kadid10k' else [fmt(q['srocc']) if q else '--', fmt(q['plcc']) if q else '--']
    L.append(' & '.join(row) + r' \\')
    for kind, lab in (('intranet60', 'RCME, 60\\% training references'), ('seeds10/intranet', 'RCME, ten further splits')):
        res = {d: final(d, kind) for d in DS}
        if all(res.values()):  # only once all four databases are complete
            row = [lab]
            for d in DS:
                q = res[d]['summary']
                row += [fmt(q[f'srocc_{STAT}']), fmt(q[f'plcc_{STAT}'])]
            L.append(' & '.join(row) + r' \\')
    pt = (J('paired_tests.json') or {}).get('mean', {}).get('topiq')  # same-split baseline, all ten splits (paired_tests.py)
    if pt:
        L += [r'\midrule', r'\multicolumn{9}{l}{\emph{(e) Same-split baseline, mean of the same 10 splits}} \\']
        L.append(' & '.join(['TOPIQ-FR fine-tuned on each split'] + ['--'] * 6 + [fmt(pt['srocc']), fmt(pt['plcc'])]) + r' \\')
    L += [r'\bottomrule', r'\end{tabularx}']
    open(os.path.join(TAB, 'intra.tex'), 'w').write('\n'.join(L))


CROSS_PUB = {  # KADID-10k -> LIVE / CSIQ / TID2013, (PLCC, SRCC): TOPIQ Table III, UniDASTN Table 4, BPCLIP Table III, BiRQA Table 2
    'WaDIQaM-FR~\\cite{bosse2018wadiqam}': {'live': (0.940, 0.947), 'csiq': (0.901, 0.909), 'tid2013': (0.834, 0.831)},
    'PieAPP~\\cite{prashnani2018pieapp}': {'live': (0.908, 0.919), 'csiq': (0.877, 0.892), 'tid2013': (0.859, 0.876)},
    'LPIPS-VGG~\\cite{zhang2018lpips}': {'live': (0.934, 0.932), 'csiq': (0.896, 0.876), 'tid2013': (0.749, 0.670)},
    'DISTS~\\cite{ding2022dists}': {'live': (0.954, 0.954), 'csiq': (0.928, 0.929), 'tid2013': (0.855, 0.830)},
    'AHIQ~\\cite{lao2022ahiq}': {'live': (0.952, 0.970), 'csiq': (0.955, 0.951), 'tid2013': (0.899, 0.901)},
    'UniDASTN~\\cite{tang2023unidastn}': {'live': (0.976, 0.973), 'csiq': (0.969, 0.967), 'tid2013': (0.917, 0.905)},
    'TOPIQ~\\cite{chen2024topiq}': {'live': (0.957, 0.974), 'csiq': (0.963, 0.969), 'tid2013': (0.916, 0.915)},
    'BPCLIP~\\cite{song2025bpclip}': {'live': (0.961, 0.975), 'csiq': (0.965, 0.970), 'tid2013': (0.922, 0.918)},
    'BiRQA~\\cite{gushchin2026birqa}': {'live': (0.967, 0.977), 'csiq': (0.966, 0.967), 'tid2013': (0.925, 0.921)},
}

CROSS_PRE = {  # arXiv preprints, (PLCC, SRCC); VTAMIQ reports SROCC only
    'VTAMIQ~\\cite{chubarau2021vtamiq}': {'live': (None, 0.974), 'csiq': (None, 0.967), 'tid2013': (None, 0.897)},
    'MQAF-R~\\cite{lan2026mqaf}': {'live': (0.913, 0.941), 'csiq': (0.903, 0.910), 'tid2013': (0.845, 0.847)},
}


def table_cross():
    c = (J('crossnet_kadid10k.json') or {}).get('targets')
    T = ['live', 'csiq', 'tid2013']
    L = [r'\begin{tabularx}{\textwidth}{lCCCCCC}', r'\toprule',
         r'\multirow{2}{*}{\textbf{Method}} & \multicolumn{2}{c}{\textbf{LIVE}} & \multicolumn{2}{c}{\textbf{CSIQ}} & \multicolumn{2}{c}{\textbf{TID2013}} \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}', r' & SROCC & PLCC & SROCC & PLCC & SROCC & PLCC \\', r'\midrule']
    best = {t: max([v[t][1] for v in CROSS_PUB.values()] + ([c[t]['srocc']] if c else [])) for t in T}
    for label, vals in CROSS_PUB.items():
        L.append(' & '.join([label] + sum([[fmt(vals[t][1], same(vals[t][1], best[t])), fmt(vals[t][0])] for t in T], [])) + r' \\')
    L += [r'\midrule', r'\multicolumn{7}{l}{\emph{arXiv preprints}} \\']
    for label, vals in CROSS_PRE.items():
        L.append(' & '.join([label] + sum([[fmt(vals[t][1]), fmt(vals[t][0])] for t in T], [])) + r' \\')
    if c:
        L.append(r'\midrule')
        L.append(' & '.join(['\\textbf{RCME (ours)}'] + sum([[fmt(c[t]['srocc'], same(c[t]['srocc'], best[t])), fmt(c[t]['plcc'])] for t in T], [])) + r' \\')
        for fn, lab in [('cross_kadid10k.json', 'Tabular heads only'),
                        ('cross_kadid10k_pix-dfr-nr-col-err.json', '\\quad w/o semantic groups (clip, dino)'),
                        ('cross_kadid10k_pix-dfr-nr-clip-dino.json', '\\quad w/o col and err')]:
            v = J(fn)
            if v:
                L.append(' & '.join([lab] + sum([[fmt(v[t]['srocc']), fmt(v[t]['plcc'])] for t in T], [])) + r' \\')
    L += [r'\bottomrule', r'\end{tabularx}']
    open(os.path.join(TAB, 'cross.tex'), 'w').write('\n'.join(L))


FEAT_ROWS = [('pix', 'pix'), ('pix+dfr', 'pix + dfr'), ('pix+dfr+nr', 'pix + dfr + nr'), ('clip+dino', 'clip + dino (semantic only)'),
             ('challenge', 'pix + dfr + nr + clip + dino (challenge groups)'), ('all-clip', 'all $-$ clip'), ('all-dino', 'all $-$ dino'),
             ('all-col', 'all $-$ col'), ('all-err', 'all $-$ err'), ('all+vgg', 'all $+$ VGG (untrained DISTS)'),
             ('all, no meta', 'all, w/o dense meta-features'), ('all', 'all seven groups')]
MODEL_ROWS = [('bagged greedy (RCME)', '\\textbf{RCME: bagged ensemble selection, all heads}'),
              ('uniform', 'Uniform average'), ('SLSQP (bounded)', 'Bounded SLSQP (challenge rule)'),
              ('best single head (OOF)', 'Best single head (inner folds)'), ('greedy', 'Ensemble selection, no bagging'),
              ('bagged greedy, no view heads', 'Bagged selection, w/o view heads'), ('bagged greedy, no RankMLP', 'Bagged selection, w/o Rank-MLP'),
              ('tabular heads only', 'Bagged selection, 17 tabular heads only'), ('TabPFN only', 'TabPFN head alone'),
              ('bagged greedy, no TabPFN', 'Bagged selection, w/o TabPFN'), ('bagged greedy, no TabICL', 'Bagged selection, w/o TabICL'),
              ('no embeddings', 'Bagged selection, w/o network embeddings'), ('no KADID-10k features', 'Bagged selection, no auxiliary data')]


def _abl_table(vals, rows, fname, first_col):
    best = {d: max([vals[k][d][0] for k, _ in rows if vals[k].get(d)] or [0]) for d in DS}
    L = [r'\begin{tabularx}{\fulllength}{lCCCCCCCC}', r'\toprule',
         r'\multirow{2}{*}{\textbf{' + first_col + r'}} & \multicolumn{2}{c}{\textbf{LIVE}} & \multicolumn{2}{c}{\textbf{CSIQ}} & \multicolumn{2}{c}{\textbf{TID2013}} & \multicolumn{2}{c}{\textbf{KADID-10k}} \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}',
         r' & SROCC & PLCC & SROCC & PLCC & SROCC & PLCC & SROCC & PLCC \\', r'\midrule']
    for k, label in rows:
        row = [label]
        for d in DS:
            v = vals[k].get(d)
            row += [fmt(v[0], same(v[0], best[d])) if v else '--', fmt(v[1]) if v else '--']
        if k in ('all', 'bagged greedy (RCME)') and rows[-1][0] == k:
            L.append(r'\midrule')
        L.append(' & '.join(row) + r' \\')
    L += [r'\bottomrule', r'\end{tabularx}']
    open(os.path.join(TAB, fname), 'w').write('\n'.join(L))


def table_ablation_features():
    vals = {k: {} for k, _ in FEAT_ROWS}
    for d in DS:
        a = J(f'ablate_feat_{d}.json') or {}
        for k, _ in FEAT_ROWS:
            if k in a:
                vals[k][d] = (a[k]['srocc'], a[k]['plcc'])
    _abl_table(vals, FEAT_ROWS, 'ablation_features.tex', 'Feature groups (CatBoost head)')
    return vals


def table_ablation_model():
    fa = J('fusion_ablation.json') or {}
    vals = {k: {d: (fa[d][k]['srocc'], fa[d][k]['plcc']) for d in DS if d in fa and k in fa[d]} for k, _ in MODEL_ROWS}
    # put the full model last
    rows = MODEL_ROWS[1:] + MODEL_ROWS[:1]
    _abl_table(vals, rows, 'ablation_model.tex', 'Ensemble configuration')
    return vals


def table_heads():
    intra = {d: J(f'intra_{d}.json') for d in DS}
    names = None
    fin = {d: final(d) for d in DS}
    for d in DS:
        if intra[d]:
            names = list(intra[d]['splits'][0]['heads'].keys())
            break
    if not names:
        return
    L = [r'\begin{tabularx}{\textwidth}{lCCCCCCCC}', r'\toprule',
         r'\multirow{2}{*}{\textbf{Head}} & \multicolumn{2}{c}{\textbf{LIVE}} & \multicolumn{2}{c}{\textbf{CSIQ}} & \multicolumn{2}{c}{\textbf{TID2013}} & \multicolumn{2}{c}{\textbf{KADID-10k}} \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}',
         r' & SROCC & $\bar{w}$ & SROCC & $\bar{w}$ & SROCC & $\bar{w}$ & SROCC & $\bar{w}$ \\', r'\midrule']
    new = {'TabPFN': 'tabpfn', 'TabICL': 'tabicl', 'Embedding SVR': 'emb'}
    for n in names + list(new) + ['Fused']:
        row = [n.replace('RankMLP', 'Rank-MLP').replace('XGBoost:', 'XGB:').replace('CB:', 'CatBoost:')]
        for d in DS:
            if not intra[d] or not fin[d]:
                row += ['--', '--']
                continue
            sp, fs, tab = intra[d]['splits'], fin[d]['splits'], [t for t in fin[d]['nets'] if n in new and t.startswith(new[n])]
            if n in new:
                if not tab:  # no embedding head on KADID-10k
                    row += ['--', '--']
                    continue
                tab = tab[0]
                from scipy.stats import spearmanr
                y, sc = labels(d)['y'], []
                for i, s in enumerate(fs):
                    q = np.load(os.path.join(EXP, 'preds_net', f'{d}_{tab}_s{i}.npz'))
                    assert q['te'].tolist() == s['test_idx']
                    sc.append(spearmanr(q['pte'], y[q['te']])[0])
                row += [fmt(float(np.mean(sc))), f"{np.mean([s['weights'][tab] for s in fs]):.3f}"]
            elif n == 'Fused':
                row += [fmt(float(np.mean([s['srocc'] for s in fs])), True), '1.000']
            else:
                row += [fmt(float(np.mean([s['heads'][n]['srocc'] for s in sp]))),
                        f"{np.mean([s['weights'][n] for s in fs]):.3f}"]
        if n == 'Fused':
            L.append(r'\midrule')
        L.append(' & '.join(row) + r' \\')
    L += [r'\bottomrule', r'\end{tabularx}']
    open(os.path.join(TAB, 'heads.tex'), 'w').write('\n'.join(L))


def fig_ablation(vals):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    keys = [k for k, _ in FEAT_ROWS]
    labels = [l.replace('$-$', '-') for _, l in FEAT_ROWS]
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    w = 0.2
    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
    for i, d in enumerate(DS):
        y = [vals[k][d][0] if vals[k].get(d) else np.nan for k in keys]
        ax.bar(np.arange(len(keys)) + (i - 1.5) * w, y, w, label=DSN[d], color=colors[i])
    ax.set_xticks(np.arange(len(keys)))
    ax.set_xticklabels(labels, rotation=20, ha='right', fontsize=8)
    ax.set_ylabel('SROCC (mean)')
    lo = np.nanmin([vals[k][d][0] for k in keys for d in DS if vals[k].get(d)])
    ax.set_ylim(max(0.5, lo - 0.03), 1.0)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(ncol=4, fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'ablation_features.pdf'))
    plt.close(fig)


def fig_scatter():
    import pickle
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.6))
    for ax, d in zip(axes, DS):
        r = final(d)
        if not r:
            ax.axis('off')
            continue
        data = labels(d)
        s0 = r['splits'][0]
        y = data['y'][s0['test_idx']]
        sign = -1 if d in ('live', 'csiq') else 1  # back to the original (D)MOS orientation
        ax.scatter(np.array(s0['pred']) * sign, y * sign, s=4, alpha=0.5, color='#4C72B0')
        ax.set_title(f"{DSN[d]}  (SROCC {s0['srocc']:.3f})", fontsize=8)
        ax.set_xlabel('Predicted', fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel('Subjective score', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, 'scatter.pdf'))
    plt.close(fig)


def table_distortion():
    """Per-distortion SROCC of the fused prediction: median over the 10 test splits of the within-split SROCC (TID2013, KADID-10k)."""
    import pickle
    from scipy.stats import spearmanr
    out = {}
    for d in ('tid2013', 'kadid10k'):
        r = final(d)
        if not r:
            continue
        data = labels(d)
        per = {}
        for s in r['splits']:
            idx = np.array(s['test_idx']); p = np.array(s['pred'])
            for t in np.unique(data['dtype'][idx]):
                m = data['dtype'][idx] == t
                if m.sum() >= 5:
                    per.setdefault(t, []).append(spearmanr(p[m], data['y'][idx][m])[0])
        out[d] = {t: float(np.nanmedian(v)) for t, v in per.items()}
    json.dump(out, open(os.path.join(EXP, 'per_distortion.json'), 'w'), indent=1)
    return out


TID_NAMES = ['Additive Gaussian noise', 'Noise in colour components', 'Spatially correlated noise', 'Masked noise',
             'High-frequency noise', 'Impulse noise', 'Quantisation noise', 'Gaussian blur', 'Image denoising', 'JPEG',
             'JPEG2000', 'JPEG transmission errors', 'JPEG2000 transmission errors', 'Non-eccentricity pattern noise',
             'Local block-wise distortions', 'Mean shift (intensity)', 'Contrast change', 'Change of colour saturation',
             'Multiplicative Gaussian noise', 'Comfort noise', 'Lossy compression of noisy images',
             'Colour quantisation with dither', 'Chromatic aberrations', 'Sparse sampling and reconstruction']


def _types_log(name):
    """type -> SROCC from an analyze_types.py log (one CatBoost head)."""
    import re
    f = os.path.join(ROOT, 'results', 'logs', name)
    txt = open(f, encoding='utf-8-sig').read()
    return {m.group(1): float(m.group(2)) for m in re.finditer(r'^(tid_\d+)\s+(-?[\d.]+)', txt, re.M)}


def table_tid_types():
    """Within-type SROCC on TID2013: one CatBoost head on the challenge groups, the same head on all groups
    (effect of the new features) and the full RCME (effect of the ensemble). Test predictions of the 10
    reference-disjoint splits are averaged per image; 22 of the 25 references occur in at least one test set."""
    from scipy.stats import spearmanr
    r = final('tid2013')
    base, allf = _types_log('types_tid_challenge.log'), _types_log('types_tid_all.log')
    data = labels('tid2013')
    acc, cnt = np.zeros(len(data['y'])), np.zeros(len(data['y']))
    for sp in r['splits']:
        acc[sp['test_idx']] += np.array(sp['pred'])
        cnt[sp['test_idx']] += 1
    ok = cnt > 0
    P = np.where(ok, acc / np.maximum(cnt, 1), np.nan)
    rows = []
    for k in range(1, 25):
        t = f'tid_{k:02d}'
        mk = ok & (data['dtype'] == t)
        rows.append((k, TID_NAMES[k - 1], base[t], allf[t], float(spearmanr(P[mk], data['y'][mk])[0])))
    rows.sort(key=lambda x: x[2])
    L = [r'\begin{tabularx}{\textwidth}{clCCCC}', r'\toprule',
         r' & & \multicolumn{3}{c}{\textbf{Single CatBoost head}} & \textbf{Full} \\', r'\cmidrule(lr){3-5}',
         r'\textbf{\#} & \textbf{Distortion type} & \textbf{Challenge} & \textbf{+ col, err} & \textbf{$\Delta$} & \textbf{RCME} \\', r'\midrule']
    for k, nm, b, a, f in rows:
        L.append(f'{k} & {nm} & {b:.3f} & {a:.3f} & {a - b:+.3f} & {f:.3f} \\\\')
    mean = [np.mean([x[j] for x in rows]) for j in (2, 3, 4)]
    L += [r'\midrule', f' & Mean over types & {mean[0]:.3f} & {mean[1]:.3f} & {mean[1] - mean[0]:+.3f} & {mean[2]:.3f} \\\\']
    L += [r'\bottomrule', r'\end{tabularx}']
    open(os.path.join(TAB, 'tid_types.tex'), 'w').write('\n'.join(L))
    json.dump({str(k): dict(name=nm, challenge=b, all_features=a, rcme=f) for k, nm, b, a, f in rows},
              open(os.path.join(EXP, 'tid_types.json'), 'w'), indent=1)


if __name__ == '__main__':
    try:
        table_tid_types()
    except Exception as e:
        print('tid types skipped', e)
    try:
        fig_scatter()
    except Exception as e:
        print('scatter skipped', e)
    try:
        table_distortion()
    except Exception as e:
        print('distortion skipped', e)
    table_intra()
    table_cross()
    v = table_ablation_features()
    table_ablation_model()
    table_heads()
    try:
        fig_ablation(v)
    except Exception as e:
        print('fig skipped', e)
    print('tables written')
