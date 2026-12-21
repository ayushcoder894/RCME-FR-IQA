"""vis group: how visible is the error?  Band-pass errors in luma and chroma, normalised by the masking activity of the reference,
and descriptors of damaged regions. CPU only, no learning, no benchmark-specific constants."""
import numpy as np
import cv2

cv2.setNumThreads(1)
EPS = 1e-3


def _opp(img):
    """Gamma-encoded opponent channels Y, Cb, Cr in [0, 1] units."""
    return cv2.cvtColor(np.asarray(img, dtype=np.float32) / 255.0, cv2.COLOR_RGB2YCrCb)[..., [0, 2, 1]]


def _bands(c, n=4):
    """Laplacian-like band-pass decomposition: n bands at octave spacing, each at its own resolution."""
    out = []
    for _ in range(n):
        low = cv2.GaussianBlur(c, (0, 0), 1.2)
        out.append(c - low)
        c = cv2.resize(low, (max(c.shape[1] // 2, 8), max(c.shape[0] // 2, 8)), interpolation=cv2.INTER_AREA)
    out.append(c)
    return out


def vis_features(d_img, r_img):
    d, r = _opp(d_img), _opp(r_img)
    s = {}
    # luma activity of the reference masks errors in all channels
    by = _bands(r[..., 0])
    act = [np.sqrt(cv2.GaussianBlur(b * b, (0, 0), 2.0)) for b in by[:-1]]
    for c, nm in enumerate(('y', 'cb', 'cr')):
        bd, br = _bands(d[..., c]), _bands(r[..., c])
        for k in range(4):
            e = np.abs(bd[k] - br[k])
            m = cv2.GaussianBlur(e * e, (0, 0), 2.0)                      # locally pooled error energy
            v = np.sqrt(m) / (0.01 + 0.6 * act[k])                        # contrast masking
            s[f'vis_{nm}{k}_mean'] = float(np.log(v.mean() + EPS))
            s[f'vis_{nm}{k}_p95'] = float(np.log(np.percentile(v, 95) + EPS))
            if nm == 'y' or k < 2:                                        # energy gained (noise) or lost (blur)
                s[f'vis_{nm}{k}_gain'] = float(np.log((bd[k] ** 2).mean() + 1e-6) - np.log((br[k] ** 2).mean() + 1e-6))
        low = bd[4] - br[4]
        s[f'vis_{nm}_low_mean'], s[f'vis_{nm}_low_std'] = float(low.mean()), float(low.std())  # global shift vs. large blotches
    # error in smooth and in textured parts of the reference
    ey = np.abs(d[..., 0] - r[..., 0])
    a = cv2.GaussianBlur(np.abs(r[..., 0] - cv2.GaussianBlur(r[..., 0], (0, 0), 1.2)), (0, 0), 4.0)
    q = np.percentile(a, [25, 75])
    lo, hi = ey[a <= q[0]].mean(), ey[a >= q[1]].mean()
    s['vis_smooth'], s['vis_texture'] = float(np.log(lo + EPS)), float(np.log(hi + EPS))
    s['vis_smooth_ratio'] = s['vis_smooth'] - s['vis_texture']
    # connected damaged regions: colour difference relative to what is typical in this image
    de = cv2.GaussianBlur(np.sqrt(((d - r) ** 2).sum(-1)), (0, 0), 2.0)
    for t in (0.03, 0.10):
        mask = (de > t).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        ar = np.sort(st[1:, cv2.CC_STAT_AREA])[::-1] / mask.size if n > 1 else np.zeros(1)
        key = f'vis_reg{int(t * 100):02d}'
        s[f'{key}_frac'], s[f'{key}_max'] = float(mask.mean()), float(ar[0])
        s[f'{key}_n'] = float(np.log1p((ar > 2e-4).sum()))
        s[f'{key}_contrast'] = float(de[mask > 0].mean()) if mask.any() else 0.0
    # exposure: where the mean shift pushes the image
    s['vis_head_r'], s['vis_foot_r'] = float((r[..., 0] > 0.9).mean()), float((r[..., 0] < 0.1).mean())
    s['vis_head_d'], s['vis_foot_d'] = float((d[..., 0] > 0.9).mean()), float((d[..., 0] < 0.1).mean())
    return {k: float(np.nan_to_num(v)) for k, v in s.items()}
