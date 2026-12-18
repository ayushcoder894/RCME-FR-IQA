"""Error-pooling and reference-content statistics (group 'err', CPU only, no learning).

Mean-pooled fidelity metrics hide spatially concentrated damage (local block replacement,
pattern noise, masked noise), banding from quantisation and colour-channel misalignment
(chromatic aberration), which are the weakest TID2013 distortion types for the mean-pooled
feature set. These features describe the distribution of the error over the image, plus a
few descriptors of the reference content that modulate visibility (e.g. a brightness shift
is judged relative to the reference brightness).
"""
import numpy as np
import cv2
from skimage.metrics import structural_similarity as sk_ssim


def _block_view(a, b=16):
    h, w = (a.shape[0] // b) * b, (a.shape[1] // b) * b
    return a[:h, :w].reshape(h // b, b, w // b, b).swapaxes(1, 2).reshape(-1, b * b)


def _gini(x):
    x = np.sort(np.abs(x).ravel()) + 1e-12
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def err_features(d_img, r_img):
    d = np.asarray(d_img, dtype=np.float32) / 255.0
    r = np.asarray(r_img, dtype=np.float32) / 255.0
    gd = cv2.cvtColor(d, cv2.COLOR_RGB2GRAY)
    gr = cv2.cvtColor(r, cv2.COLOR_RGB2GRAY)
    s = {}
    e = np.abs(gd - gr)
    q = np.percentile(e, [50, 90, 99])
    s['err_abs_p50'], s['err_abs_p90'], s['err_abs_p99'] = map(float, q)
    s['err_gini'] = _gini(e)
    # block-level MSE distribution (spatial concentration of the damage)
    bm = (_block_view(gd - gr) ** 2).mean(1)
    bq = np.percentile(bm, [50, 90, 99])
    s['err_blk_p50'], s['err_blk_p90'], s['err_blk_p99'] = map(lambda v: float(np.log10(v + 1e-8)), bq)
    s['err_abs_max_blk'] = float(np.log10(bm.max() + 1e-8))
    s['err_blk_frac_hi'] = float((bm > 10 * (np.median(bm) + 1e-8)).mean())
    s['err_blk_gini'] = _gini(bm)
    # flattened / replaced blocks: local std collapses in d but not in r
    sd_d, sd_r = _block_view(gd).std(1), _block_view(gr).std(1)
    s['err_flat_blocks'] = float(((sd_d < 0.004) & (sd_r > 0.02)).mean())
    s['err_blk_std_lr_p10'] = float(np.percentile(np.log((sd_d + 1e-3) / (sd_r + 1e-3)), 10))
    s['err_blk_std_lr_p90'] = float(np.percentile(np.log((sd_d + 1e-3) / (sd_r + 1e-3)), 90))
    # local SSIM map pooling
    _, smap = sk_ssim(gd, gr, data_range=1.0, full=True)
    sq = np.percentile(smap, [1, 5, 25])
    s['err_ssim_p01'], s['err_ssim_p05'], s['err_ssim_p25'] = map(float, sq)
    s['err_ssim_std'] = float(smap.std())
    # quantisation / banding: loss of distinct grey levels, histogram sparsity
    ud = len(np.unique((gd * 255).astype(np.uint8)))
    ur = len(np.unique((gr * 255).astype(np.uint8)))
    s['err_levels_lr'] = float(np.log(ud / max(ur, 1)))
    hd = np.bincount((gd * 255).astype(np.uint8).ravel(), minlength=256)
    hr = np.bincount((gr * 255).astype(np.uint8).ravel(), minlength=256)
    s['err_hist_empty_diff'] = float((hd == 0).mean() - (hr == 0).mean())
    s['err_flat_grad_diff'] = float((np.hypot(*np.gradient(gd)) < 1e-4).mean() - (np.hypot(*np.gradient(gr)) < 1e-4).mean())
    # colour-channel misalignment (chromatic aberration): edge correlation between R and B
    def edge(c):
        return cv2.Sobel(c, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(c, cv2.CV_32F, 0, 1) ** 2
    def corr(a, b):
        a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
        return float(a.dot(b) / (np.sqrt(a.dot(a) * b.dot(b)) + 1e-12))
    s['err_rb_edge_corr_diff'] = corr(edge(d[..., 0]), edge(d[..., 2])) - corr(edge(r[..., 0]), edge(r[..., 2]))
    s['err_rg_edge_corr_diff'] = corr(edge(d[..., 0]), edge(d[..., 1])) - corr(edge(r[..., 0]), edge(r[..., 1]))
    s['err_chroma_resid_p99'] = float(np.percentile(np.abs((d - d.mean(-1, keepdims=True)) - (r - r.mean(-1, keepdims=True))).max(-1), 99))
    # reference content descriptors (visibility modulators)
    s['err_ref_L_mean'] = float(gr.mean())
    s['err_ref_L_std'] = float(gr.std())
    s['err_ref_SI'] = float(np.hypot(cv2.Sobel(gr, cv2.CV_32F, 1, 0), cv2.Sobel(gr, cv2.CV_32F, 0, 1)).mean())
    rg_, yb_ = r[..., 0] - r[..., 1], 0.5 * (r[..., 0] + r[..., 1]) - r[..., 2]
    s['err_ref_colorful'] = float(np.sqrt(rg_.std() ** 2 + yb_.std() ** 2) + 0.3 * np.sqrt(rg_.mean() ** 2 + yb_.mean() ** 2))
    s['err_ref_dark_frac'] = float((gr < 0.15).mean())
    s['err_ref_bright_frac'] = float((gr > 0.85).mean())
    return s
