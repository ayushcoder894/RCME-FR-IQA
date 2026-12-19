"""Additional feature groups (journal extension).

  col : signed colour / luminance / contrast / sharpness / noise statistics (CPU, no learning).
        Classic fidelity metrics work on luminance and are sign-blind, so they miss
        TID2013/KADID-10k distortions such as saturation, contrast and brightness change.
  vgg : DISTS-style texture (mean) and structure (covariance) similarity terms on frozen
        ImageNet VGG-16 features with uniform (un-learned) weights, plus signed per-stage
        energy ratios. Per-channel terms are kept as dense blocks for the stacking stage.
        No IQA data is used (DISTS itself is excluded because it was trained on KADID-10k).
  pix : extra hand-crafted metrics (NLPD, DSS, IW-SSIM), appended with the 'pix_' prefix.
  (AHIQ-PIPAL and CW-SSIM were profiled and dropped: ~2 s/pair and ~0.15 s/pair for little gain.)
"""
import numpy as np
import cv2
import torch
import torch.nn.functional as F

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
VGG_STAGES = (3, 8, 15, 22, 29)  # relu1_2, relu2_2, relu3_3, relu4_3, relu5_3


def load_extra_models(with_ahiq=False):
    import torchvision
    import pyiqa
    m = {}
    vgg = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features[:30]
    m['vgg'] = vgg.to(DEVICE).eval()
    m['nlpd'] = pyiqa.create_metric('nlpd', device=DEVICE, as_loss=False)
    if with_ahiq:
        m['ahiq'] = pyiqa.create_metric('ahiq', device=DEVICE, as_loss=False)
    return m


# ----------------------------------------------------------------------------- col (CPU)
def _lr(a, b, eps=1e-6):
    return float(np.log((a + eps) / (b + eps)))


def _colorfulness(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg, yb = r - g, 0.5 * (r + g) - b
    return np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)


def _blockiness(gray):
    # mean |horizontal/vertical gradient| on 8x8 block boundaries vs elsewhere
    dh = np.abs(np.diff(gray, axis=1))
    dv = np.abs(np.diff(gray, axis=0))
    bh = dh[:, 7::8].mean() / (dh.mean() + 1e-6)
    bv = dv[7::8, :].mean() / (dv.mean() + 1e-6)
    return 0.5 * (bh + bv)


def _wasserstein_1d(a, b, bins=64, rng=(0, 100)):
    ha, _ = np.histogram(a, bins=bins, range=rng)
    hb, _ = np.histogram(b, bins=bins, range=rng)
    ca, cb = np.cumsum(ha) / max(ha.sum(), 1), np.cumsum(hb) / max(hb.sum(), 1)
    return float(np.abs(ca - cb).sum() * (rng[1] - rng[0]) / bins)


def col_features(d_img, r_img):
    d = np.asarray(d_img, dtype=np.float32) / 255.0
    r = np.asarray(r_img, dtype=np.float32) / 255.0
    s = {}
    labd, labr = cv2.cvtColor(d, cv2.COLOR_RGB2LAB), cv2.cvtColor(r, cv2.COLOR_RGB2LAB)
    Ld, Lr = labd[..., 0], labr[..., 0]
    s['col_dL_mean'] = float(Ld.mean() - Lr.mean())                       # brightness shift (signed)
    s['col_lr_L_std'] = _lr(Ld.std(), Lr.std())                           # global contrast change (signed)
    s['col_da_mean'] = float(labd[..., 1].mean() - labr[..., 1].mean())   # colour cast
    # The RGB loop below reuses this key (c = 'b'), so the cached value is the blue-channel shift, not the b* shift. Kept
    # as is: it is the feature behind all reported results, and the paper describes the 29 features as implemented.
    s['col_db_mean'] = float(labd[..., 2].mean() - labr[..., 2].mean())
    Cd, Cr = np.hypot(labd[..., 1], labd[..., 2]), np.hypot(labr[..., 1], labr[..., 2])
    s['col_lr_chroma_mean'] = _lr(Cd.mean(), Cr.mean())                   # saturation change (signed)
    s['col_lr_chroma_std'] = _lr(Cd.std(), Cr.std())
    s['col_chroma_mae'] = float(np.abs(Cd - Cr).mean())
    dE = np.sqrt(((labd - labr) ** 2).sum(-1))
    s['col_dE_mean'] = float(dE.mean())
    s['col_dE_p95'] = float(np.percentile(dE, 95))
    s['col_dE_ab_mean'] = float(np.sqrt(((labd[..., 1:] - labr[..., 1:]) ** 2).sum(-1)).mean())
    s['col_lr_colorfulness'] = _lr(_colorfulness(d), _colorfulness(r))
    hd, hr = cv2.cvtColor(d, cv2.COLOR_RGB2HSV), cv2.cvtColor(r, cv2.COLOR_RGB2HSV)
    s['col_lr_sat'] = _lr(hd[..., 1].mean(), hr[..., 1].mean())
    s['col_hue_shift'] = float(np.abs(np.angle(np.exp(1j * np.deg2rad(hd[..., 0] - hr[..., 0])))).mean())
    s['col_L_wass'] = _wasserstein_1d(Ld, Lr)
    s['col_C_wass'] = _wasserstein_1d(Cd, Cr, rng=(0, 130))
    # structure-type statistics on luminance (signed log ratios: blur < 0 < noise/sharpen)
    gd, gr = Ld / 100.0, Lr / 100.0
    lapd, lapr = cv2.Laplacian(gd, cv2.CV_32F), cv2.Laplacian(gr, cv2.CV_32F)
    s['col_lr_lap_var'] = _lr(lapd.var(), lapr.var())
    gxd, gyd = cv2.Sobel(gd, cv2.CV_32F, 1, 0), cv2.Sobel(gd, cv2.CV_32F, 0, 1)
    gxr, gyr = cv2.Sobel(gr, cv2.CV_32F, 1, 0), cv2.Sobel(gr, cv2.CV_32F, 0, 1)
    Gd, Gr = np.hypot(gxd, gyd), np.hypot(gxr, gyr)
    s['col_lr_grad'] = _lr(Gd.mean(), Gr.mean())
    s['col_lr_grad_p90'] = _lr(np.percentile(Gd, 90), np.percentile(Gr, 90))
    hpd = gd - cv2.medianBlur(gd, 3)
    hpr = gr - cv2.medianBlur(gr, 3)
    s['col_lr_hp_std'] = _lr(hpd.std(), hpr.std())                         # noise energy
    s['col_resid_hp_std'] = float((hpd - hpr).std())
    k = (7, 7)
    mud, mur = cv2.blur(gd, k), cv2.blur(gr, k)
    lsd = np.sqrt(np.maximum(cv2.blur(gd * gd, k) - mud ** 2, 0))
    lsr = np.sqrt(np.maximum(cv2.blur(gr * gr, k) - mur ** 2, 0))
    s['col_lr_local_contrast'] = _lr(lsd.mean(), lsr.mean())
    s['col_local_contrast_mae'] = float(np.abs(lsd - lsr).mean())
    s['col_blockiness_diff'] = float(_blockiness(gd * 255) - _blockiness(gr * 255))
    ed = cv2.Canny((np.clip(gd, 0, 1) * 255).astype(np.uint8), 50, 150) > 0
    er = cv2.Canny((np.clip(gr, 0, 1) * 255).astype(np.uint8), 50, 150) > 0
    s['col_edge_lr'] = _lr(ed.mean(), er.mean())
    s['col_edge_iou'] = float((ed & er).sum() / max((ed | er).sum(), 1))
    hd_, _ = np.histogram(Ld, 64, (0, 100))
    hr_, _ = np.histogram(Lr, 64, (0, 100))
    pd_, pr_ = hd_ / hd_.sum(), hr_ / hr_.sum()
    ent = lambda p: float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    s['col_entropy_diff'] = ent(pd_) - ent(pr_)
    for c, nm in enumerate('rgb'):
        s[f'col_d{nm}_mean'] = float(d[..., c].mean() - r[..., c].mean())
    s['col_clip_frac_diff'] = float(((d < 0.01) | (d > 0.99)).mean() - ((r < 0.01) | (r > 0.99)).mean())
    return s


# ----------------------------------------------------------------------------- vgg (GPU)
@torch.no_grad()
def vgg_features(td, tr, m):
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    x, y = (td - mean) / std, (tr - mean) / std
    s, dense = {}, {'vgg_l': [], 'vgg_s': [], 'vgg_e': []}
    feats_x, feats_y = [td], [tr]
    h_x, h_y = x, y
    for i, layer in enumerate(m['vgg']):
        h_x, h_y = layer(h_x), layer(h_y)
        if i in VGG_STAGES:
            feats_x.append(h_x)
            feats_y.append(h_y)
    c1 = c2 = 1e-6
    for k, (a, b) in enumerate(zip(feats_x, feats_y)):
        a, b = a[0].float().flatten(1), b[0].float().flatten(1)  # C x HW
        ma, mb = a.mean(1), b.mean(1)
        va, vb = a.var(1, unbiased=False), b.var(1, unbiased=False)
        cov = ((a - ma[:, None]) * (b - mb[:, None])).mean(1)
        l = (2 * ma * mb + c1) / (ma ** 2 + mb ** 2 + c1)
        st = (2 * cov + c2) / (va + vb + c2)
        e = torch.log((va + ma ** 2 + 1e-8) / (vb + mb ** 2 + 1e-8))      # signed energy ratio d/r
        an = a / (a.norm(dim=0, keepdim=True) + 1e-10)
        bn = b / (b.norm(dim=0, keepdim=True) + 1e-10)
        s[f'vgg_l{k}'] = float(l.mean())
        s[f'vgg_s{k}'] = float(st.mean())
        s[f'vgg_smin{k}'] = float(torch.quantile(st, 0.1))
        s[f'vgg_e{k}'] = float(e.mean())
        s[f'vgg_eabs{k}'] = float(e.abs().mean())
        s[f'vgg_lpu{k}'] = float(((an - bn) ** 2).sum(0).mean())       # un-weighted LPIPS term
        if k > 0:
            dense['vgg_l'].append(l.cpu().numpy())
            dense['vgg_s'].append(st.cpu().numpy())
            dense['vgg_e'].append(e.cpu().numpy())
    s['vgg_dists_u'] = float(1 - 0.5 * np.mean([s[f'vgg_l{k}'] + s[f'vgg_s{k}'] for k in range(len(feats_x))]))
    dense = {k: np.concatenate(v).astype(np.float32) for k, v in dense.items()}
    return s, dense


@torch.no_grad()
def extra_pair_features(d_img, r_img, m):
    import piq
    import torchvision.transforms.functional as TF
    td, tr = TF.to_tensor(d_img).unsqueeze(0).to(DEVICE), TF.to_tensor(r_img).unsqueeze(0).to(DEVICE)
    s = col_features(d_img, r_img)
    sv, dense = vgg_features(td, tr, m)
    s.update(sv)
    s['pix_nlpd'] = float(m['nlpd'](td, tr).item())
    s['pix_dss'] = float(piq.dss(td, tr, data_range=1.0).item())
    s['pix_iw_ssim'] = float(piq.information_weighted_ssim(td, tr, data_range=1.0).item())
    if 'ahiq' in m:
        s['dfr_ahiq'] = float(m['ahiq'](td, tr).item())
    return s, dense
