"""Final measurement F4: what equal pool means do to pooled correlations (protocol: results/exp/design_freeze.md, 2027-01-01).

python pool_effect.py directions   the published directions of the metrics agree with each other on PIPAL images, no rating is used
python pool_effect.py mor          KADID-10k values of five metrics from extract_more.py -> f4_kadid_metrics.npz, and a check of this machine
python pool_effect.py run          the measurement, once -> f4_pool_effect.json
python pool_effect.py selftest     made-up numbers, no rating is read

For every predictor and database: pair = pooled SROCC of the scores; removed = the same after the pool mean of the SCORES is removed (no rating
enters); change = removed - pair; inside = mean SROCC inside a reference; share = part of the variance of the scores that lies between pools."""
import os
import sys
import json
import time
import pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_tests as T
import feature_model as F
from final_tests import OUT, srocc
from feature_model import pool_mean

RES, MOR = os.path.join(OUT, 'f4_pool_effect.json'), os.path.join(OUT, 'f4_kadid_metrics.npz')
RELATIVE, ABSOLUTE = ('tid2013', 'pipal'), ('live', 'csiq', 'kadid10k')
DBS = RELATIVE + ABSOLUTE
PREDICTED = {'tid2013': 1, 'pipal': 1, 'live': -1, 'csiq': -1}  # sign of the mean change; none is predicted for KADID-10k
# column and published direction (+1: higher = better)
CLASSICAL = {'PSNR': ('pix_psnr', 1), 'SSIM': ('pix_ssim', 1), 'MS-SSIM': ('pix_ms_ssim', 1), 'IW-SSIM': ('pix_iw_ssim', 1), 'VIFp': ('pix_vif', 1),
             'VIF': ('mor_vif_sp', 1), 'FSIM': ('pix_fsim', 1), 'GMSD': ('pix_gmsd', -1), 'VSI': ('pix_vsi', 1), 'MDSI': ('pix_mdsi', -1),
             'HaarPSI': ('pix_haarpsi', 1), 'NLPD': ('pix_nlpd', -1), 'DSS': ('pix_dss', 1)}
LEARNED = {'LPIPS (AlexNet)': ('dfr_lpips_alex', -1), 'LPIPS (VGG)': ('dfr_lpips_vgg', -1), 'LPIPS+ (VGG)': ('mor_lpips_vggp', -1),
           'ST-LPIPS': ('mor_stlpips_vgg', -1), 'PieAPP': ('dfr_pieapp', -1), 'DeepDC': ('mor_deepdc', -1), 'MS-SWD': ('mor_msswd', -1)}
RATED = {'DISTS (KADID-10k)': ('kad_dists', -1), 'WaDIQaM (KADID-10k)': ('kad_wadiqam', 1), 'TOPIQ (KADID-10k)': ('kad_topiq', 1),
         'TOPIQ (PIPAL)': ('dfr_topiq_pipal', 1)}  # trained on ratings of a database of this table: shown, not part of the means
METRICS = {**CLASSICAL, **LEARNED}
# change on TID2013, LIVE, CSIQ printed on 2026-12-23 (E22b); the PIPAL values of some of them were looked at in the exploration of that day
SEEN = ('PSNR', 'SSIM', 'MS-SSIM', 'IW-SSIM', 'VIFp', 'FSIM', 'GMSD', 'VSI', 'MDSI', 'HaarPSI', 'NLPD', 'DSS', 'LPIPS (AlexNet)', 'LPIPS (VGG)', 'PieAPP')


def metric_scores(db, group):
    X, names, g = F.table(db)
    col = {n: X[:, i] for i, n in enumerate(names)}
    if db == 'kadid10k':
        with np.load(MOR) as z:
            keys = z['keys'].tolist()
            with np.load(F.FEAT) as f:
                assert keys == f['kadid10k_keys'].tolist()
            from poolfr import load_db
            at = {k: j for j, k in enumerate(keys)}
            ix = [at[F.key(i['dtype'], i['dist'])] for i in load_db(db)]
            col.update({n: z[n][ix] for n in z.files if n != 'keys'})
    return {m: s * col[c] for m, (c, s) in group.items() if c in col}, g


def model_scores(db):
    """Stored scores of trained models, mean over the seeds is taken of the results, not of the scores: {name: [vectors]}."""
    out = {}
    if db == 'pipal':
        return out  # training data of most of them
    for a in list(T.ARMS) + ['f1-public']:
        if db == 'kadid10k' and a.startswith('f2'):
            continue
        for form in ('plain', 'anchored'):
            out[f'{a} {form}'] = [T.forms(t, db)[form] for t in T.tags(a)]
    with np.load(F.SCORES) as z:
        for r in ('tabpfn', 'trees'):
            for c in ('full', 'classical'):
                for f in ('usual', 'mundlak', 'centred'):
                    out[f'{r}-{c}-{f}'] = [z[f'{r}-{c}-{f}-pair-s{s}_{db}'] for s in F.SEEDS]
    if db != 'kadid10k':
        D = os.path.join(T.ROOT, 'results', 'exp', 'cross_heads')
        for n, f in {'FF-TabPFN (KADID-10k)': 'tabpfn', 'TabICL (KADID-10k)': 'tabicl', 'TOPIQ-FR, ours (KADID-10k)': 'net-e6-c320-f2',
                     'ConvNeXt-T (KADID-10k)': 'fr-cnxt-e6-c320', 'DINOv2-S (KADID-10k)': 'fr-dinos-e6-c320'}.items():
            with np.load(os.path.join(D, f + '.npz')) as z:
                out[n] = [z[db]]
    return out


def share(v, g):
    return float(pool_mean(v, g).var() / np.var(v))


def describe(p, y, g):
    from scipy.stats import pearsonr
    c = pool_mean(p, g)
    a, b = srocc(p, y), srocc(p - c, y)
    within = float(pearsonr(p - c, y - pool_mean(y, g))[0])
    return dict(pair=a, removed=b, change=b - a, inside=float(np.mean([srocc(p[g == u], y[g == u]) for u in np.unique(g)])), share=share(p, g),
                plcc=float(pearsonr(p, y)[0]), plcc_identity=within * float(np.sqrt(1 - share(p, g))))


def boot_changes(V, y, g, seed):
    """Changes of all predictors per draw of whole references (draws x predictors), the same draws for all."""
    from scipy.stats import rankdata
    ug = np.unique(g)
    where = [np.where(g == u)[0] for u in ug]
    A = np.column_stack(V + [v - pool_mean(v, g) for v in V])
    rng, out, k = np.random.default_rng([0, seed]), np.empty((T.DRAWS, len(V))), len(V)
    for d in range(T.DRAWS):
        r = np.concatenate([where[j] for j in rng.integers(0, len(ug), len(ug))])
        Q, t = rankdata(A[r], axis=0), rankdata(y[r])
        Q, t = Q - Q.mean(0), t - t.mean()
        c = (Q * t[:, None]).sum(0) / np.sqrt((Q * Q).sum(0) * (t * t).sum())
        out[d] = c[k:] - c[:k]
    return out


def ci(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def measure(db, i):
    """Everything for one database. Runs in its own process."""
    y = F.ratings(db)
    S, g = metric_scores(db, METRICS)
    R, _ = metric_scores(db, RATED)
    if db == 'kadid10k':
        R = {m: v for m, v in R.items() if 'KADID' not in m}
    if db == 'pipal':
        R = {m: v for m, v in R.items() if 'PIPAL' not in m}
    M = model_scores(db)
    assert set(S) == set(METRICS) and all(np.isfinite(v).all() and len(v) == len(y) for v in list(S.values()) + list(R.values()) + sum(M.values(), []))
    yr = y - pool_mean(y, g)  # the same ratings made pool-relative
    names = list(S)
    B = boot_changes([S[m] for m in names] + list(R.values()), y, g, i)
    out = dict(images=len(y), references=len(np.unique(g)), rating_share=share(y, g), metrics={}, models={})
    for j, (m, v) in enumerate({**S, **R}.items()):
        out['metrics'][m] = dict(describe(v, y, g), ci95=ci(B[:, j]), in_mean=m in S)
        if db in ABSOLUTE:
            out['metrics'][m]['ratings_made_relative'] = {k: x for k, x in describe(v, yr, g).items() if k in ('pair', 'removed', 'change')}
    for m, vs in M.items():
        q = [describe(v, y, g) for v in vs]
        out['models'][m] = {k: float(np.mean([x[k] for x in q])) for k in q[0]}

    def mean(sel):
        js = [names.index(m) for m in sel]
        b = B[:, js].mean(1)
        return dict(n=len(js), change=float(np.mean([out['metrics'][m]['change'] for m in sel])), ci95=ci(b), higher=int(sum(out['metrics'][m]['change'] > 0 for m in sel)),
                    p=float(min(1.0, 2 * (1 + min((b <= 0).sum(), (b >= 0).sum())) / (T.DRAWS + 1))))
    out['mean'] = {'all': mean(names), 'classical': mean(list(CLASSICAL)), 'learned': mean(list(LEARNED)), 'not seen before': mean([m for m in names if m not in SEEN])}
    from scipy.stats import kendalltau
    a, b, s = [[out['metrics'][m][k] for m in names] for k in ('pair', 'removed', 'share')]
    out['order_of_metrics'] = dict(kendall_pair_removed=float(kendalltau(a, b)[0]), best_pair=names[int(np.argmax(a))], best_removed=names[int(np.argmax(b))],
                                   pairs_reversed=int(sum((a[i] - a[j]) * (b[i] - b[j]) < 0 for i in range(len(a)) for j in range(i))), pairs=len(a) * (len(a) - 1) // 2)
    out['share_against_change'] = srocc(s, [out['metrics'][m]['change'] for m in names])
    if db in ABSOLUTE:
        out['mean_with_ratings_made_relative'] = float(np.mean([out['metrics'][m]['ratings_made_relative']['change'] for m in names]))
    return db, out


def run():
    from concurrent.futures import ProcessPoolExecutor
    assert not os.path.exists(RES), f'{RES} exists: measured once'
    with open(os.path.join(OUT, 'scorings.log'), 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} pool_effect F4 {",".join(DBS)} final\n')
    with ProcessPoolExecutor(len(DBS)) as ex:
        D = dict(ex.map(measure, DBS, range(len(DBS))))
    for db, p in zip(PREDICTED, T.holm([D[db]['mean']['all']['p'] for db in PREDICTED])):
        m = D[db]['mean']['all']
        m['p_holm'], m['as_predicted'] = p, bool(p < .05 and m['change'] * PREDICTED[db] > 0)
    json.dump(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), draws=T.DRAWS, databases=D), open(RES, 'w'), indent=1)
    for db, d in D.items():
        print(f'\n=== {db} ({"pool-relative" if db in RELATIVE else "absolute"} ratings), {d["references"]} references, {d["images"]} images, between-pool share of the ratings {d["rating_share"]:.4f}')
        for k, v in d['mean'].items():
            extra = f' Holm {v["p_holm"]:.4f} as predicted: {v["as_predicted"]}' if 'p_holm' in v else ''
            print(f'mean change, {k:16s} {v["change"]:+.4f} [{v["ci95"][0]:+.4f}, {v["ci95"][1]:+.4f}] p {v["p"]:.4f}{extra}; higher for {v["higher"]} of {v["n"]}')
        print('order of the metrics:', json.dumps(d['order_of_metrics']), '| share of the scores between pools against change, SROCC', round(d['share_against_change'], 3))
        if db in ABSOLUTE:
            print(f'mean change with the ratings made pool-relative: {d["mean_with_ratings_made_relative"]:+.4f}')
        for m, v in d['metrics'].items():
            r = v.get('ratings_made_relative')
            print(f'  {m:22s} pair {v["pair"]:.4f} removed {v["removed"]:.4f} change {v["change"]:+.4f} [{v["ci95"][0]:+.4f}, {v["ci95"][1]:+.4f}] inside {v["inside"]:.4f} share {v["share"]:.3f}'
                  f' PLCC {v["plcc"]:.4f} identity {v["plcc_identity"]:.4f}' + (f' | ratings made relative: {r["pair"]:.4f} -> {r["removed"]:.4f}' if r else '') + ('' if v['in_mean'] else '  (not in the means)'))
        for m, v in d['models'].items():
            print(f'  {m:30s} pair {v["pair"]:.4f} removed {v["removed"]:.4f} change {v["change"]:+.4f} inside {v["inside"]:.4f} share {v["share"]:.3f}')
    print('RUN DONE')


def directions():
    S, _ = metric_scores('pipal', {**METRICS, **RATED})
    base = S['MDSI']
    r = {m: srocc(v, base) for m, v in S.items()}
    print({m: round(v, 3) for m, v in r.items()})
    assert min(r.values()) > 0, 'a metric points the other way'
    print('DIRECTIONS AGREE')


def mor():
    """Reads the saved parts of extract_more.py. VIF of the pyiqa package is not finite for one reference of KADID-10k (I23): a quadratic form
    that cannot be negative comes out slightly negative in 32-bit arithmetic. Only the values that are not finite are computed again, with this
    form limited to 0 from below; 20 other pairs are computed in the same way and must equal their stored values."""
    import glob
    import torch
    import pyiqa
    import features as FT
    from poolfr import load_db
    feat = os.environ.get('RCME_FEATURES', os.path.join(T.ROOT, 'results', 'features'))
    its, got = load_db('kadid10k'), {}
    for f in glob.glob(os.path.join(feat, 'kadid10k_more_chunks', '*.pkl')):
        with open(f, 'rb') as h:
            got.update(pickle.load(h))
    names = sorted(got[its[0]['dist']][0])
    X = np.array([[got[i['dist']][0][n] for n in names] for i in its], float)
    assert len(names) == 5
    c = names.index('mor_vif_sp')
    bad = np.where(~np.isfinite(X[:, c]))[0]
    assert np.isfinite(np.delete(X, c, 1)).all() and len(bad) <= 125
    print('VIF not finite:', len(bad), 'pairs of', sorted({its[i]['ref_id'] for i in bad}))
    m = pyiqa.create_metric('vif', device=FT.DEVICE, as_loss=False)
    old = m.net.refparams_vecgsm

    def limited(org):
        ss, l, cu = old(org)
        return [v.clamp(min=0) for v in ss], l, cu
    m.net.refparams_vecgsm = limited
    same = np.random.RandomState(0).permutation(np.setdiff1d(np.arange(len(its)), bad))[:20]
    with torch.no_grad():
        for i in np.concatenate([same, bad]):
            d, r = FT.load_rgb(its[i]['dist']), FT.load_rgb(its[i]['ref'])
            v = float(m(FT.to_t(d), FT.to_t(r)).item())
            assert np.isfinite(v) and (i in bad or abs(v - X[i, c]) < 1e-4), (its[i]['dist'], v, X[i, c])
            if i in bad:
                X[i, c] = v
    print('computed again:', len(bad), '; 20 other pairs agree with their stored values')
    at = {F.key(i['dtype'], i['dist']): j for j, i in enumerate(its)}
    with np.load(F.FEAT) as f:
        keys = f['kadid10k_keys']
    ix = [at[k] for k in keys.tolist()]
    assert np.isfinite(X).all()
    np.savez(MOR, keys=keys, **{n: X[ix, j].astype(np.float32) for j, n in enumerate(names)})
    print('KADID-10k:', names, X.shape)
    done = {}
    for f in glob.glob(os.path.join(feat, 'csiq_more_chunks', '*.pkl')):
        with open(f, 'rb') as h:
            done.update(pickle.load(h))
    Xc, all_names, _ = F.table('csiq')
    rows = [(j, done[i['dist']][0]) for j, i in enumerate(load_db('csiq')) if i['dist'] in done]
    for n in names:
        a, b = np.array([Xc[j, all_names.index(n)] for j, _ in rows]), np.array([v[n] for _, v in rows])
        print(f'check of this machine, {n}: {len(rows)} CSIQ pairs, largest difference {np.abs(a - b).max():.2e}, SROCC {srocc(a, b):.6f}')
        assert srocc(a, b) > .999


def selftest():
    T.DRAWS = 200
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(40), 30)
    y, level = rng.normal(size=1200), rng.normal(size=40)[g]
    y -= pool_mean(y, g)
    a, b = y + level + .5 * rng.normal(size=1200), y + .5 * rng.normal(size=1200)
    for v in (a, b):
        q = describe(v, y, g)
        assert abs(q['plcc'] - q['plcc_identity']) < 1e-9  # exact when all pools have the same mean rating
    B = boot_changes([a, b], y, g, 0)
    assert np.percentile(B[:, 0], 2.5) > .05 and describe(a, y, g)['change'] > .05 > abs(describe(b, y, g)['change'])
    q = describe(a, y + 1.5 * level, g)
    assert q['change'] < 0  # the pool levels are real: removing them costs
    print('SELFTEST PASSED')


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) == 2 else ''
    if what not in ('directions', 'mor', 'run', 'selftest'):
        raise SystemExit(__doc__)
    dict(directions=directions, mor=mor, run=run, selftest=selftest)[what]()
