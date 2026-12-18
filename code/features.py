"""Feature extraction for full-reference IQA (journal version of the LoViF 2026 SIQA pipeline).

Feature groups (names are used by the ablation study):
  pix   : hand-crafted full-reference fidelity metrics (no learning)
  dfr   : learned perceptual FR metrics whose training data does NOT overlap the
          evaluation benchmarks (LPIPS: BAPPS, PieAPP: PieAPP, TOPIQ-FR: PIPAL)
  nr    : no-reference quality priors applied to both images (MUSIQ-KonIQ, CLIP-IQA)
  clip  : CLIP semantic distances + text-anchored quality drift (+ dense blocks)
  dino  : DINOv2 global distance + patch-similarity distribution statistics (+ dense blocks)

DISTS and the default TOPIQ-FR are deliberately excluded because they were trained on
KADID-10k, one of the evaluation benchmarks.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import skew, kurtosis
from skimage.metrics import structural_similarity as sk_ssim

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

GOOD_PROMPT = "A pristine, perfectly sharp, high-resolution masterpiece photograph."
BAD_PROMPT = "A blurry, noisy, heavily compressed, distorted, low-quality image."


def load_models():
    import open_clip
    import pyiqa
    import timm
    m = {}
    clipH, _, preH = open_clip.create_model_and_transforms('ViT-L-14', pretrained='openai')
    m['clipH'], m['clipH_pre'] = clipH.to(DEVICE).eval(), preH
    tok = open_clip.get_tokenizer('ViT-L-14')
    with torch.no_grad():
        t = clipH.encode_text(tok([GOOD_PROMPT, BAD_PROMPT]).to(DEVICE)).float()
        t = F.normalize(t, dim=-1).cpu().numpy()
    m['t_good'], m['t_bad'] = t[0], t[1]
    clipL, _, preL = open_clip.create_model_and_transforms('ViT-B-16', pretrained='openai')
    m['clipL'], m['clipL_pre'] = clipL.to(DEVICE).eval(), preL
    dino = timm.create_model('vit_large_patch14_dinov2.lvd142m', pretrained=True,
                             dynamic_img_size=True, num_classes=0)
    m['dino'] = dino.to(DEVICE).eval()
    m['lpips_alex'] = pyiqa.create_metric('lpips', device=DEVICE, as_loss=False)
    m['lpips_vgg'] = pyiqa.create_metric('lpips-vgg', device=DEVICE, as_loss=False)
    m['pieapp'] = pyiqa.create_metric('pieapp', device=DEVICE, as_loss=False)
    m['topiq_pipal'] = pyiqa.create_metric('topiq_fr-pipal', device=DEVICE, as_loss=False)
    m['musiq'] = pyiqa.create_metric('musiq', device=DEVICE, as_loss=False)
    m['clipiqa'] = pyiqa.create_metric('clipiqa', device=DEVICE, as_loss=False)
    return m


def to_t(img):
    import torchvision.transforms.functional as TF
    return TF.to_tensor(img).unsqueeze(0).to(DEVICE)


@torch.no_grad()
def clip_emb(model, pre, img):
    with torch.autocast('cuda', dtype=torch.float16):
        e = model.encode_image(pre(img).unsqueeze(0).to(DEVICE))
    e = e.float()
    return F.normalize(e, dim=-1)[0].cpu().numpy()


@torch.no_grad()
def dino_feats(model, img, size):
    import torchvision.transforms as T
    tf = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC), T.ToTensor(),
                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    with torch.autocast('cuda', dtype=torch.float16):
        x = model.forward_features(tf(img).unsqueeze(0).to(DEVICE))
    x = x.float()[0]
    npre = getattr(model, 'num_prefix_tokens', 1)
    cls = F.normalize(x[0], dim=-1).cpu().numpy()
    patches = F.normalize(x[npre:], dim=-1).cpu().numpy()
    return cls, patches


@torch.no_grad()
def reference_side(img, m):
    """Features that depend on one image only (cached per reference)."""
    t = to_t(img)
    out = {
        'clipH': clip_emb(m['clipH'], m['clipH_pre'], img),
        'clipL': clip_emb(m['clipL'], m['clipL_pre'], img),
        'musiq': float(m['musiq'](t).item()),
        'clipiqa': float(m['clipiqa'](t).item()),
    }
    for s in (224, 336):
        out[f'dino_cls_{s}'], out[f'dino_patch_{s}'] = dino_feats(m['dino'], img, s)
    return out


def patch_stats(pc, prefix):
    q = np.percentile(pc, [5, 10, 25, 50, 75])
    return {
        f'{prefix}_mean': pc.mean(), f'{prefix}_min': pc.min(), f'{prefix}_std': pc.std(),
        f'{prefix}_skew': float(np.nan_to_num(skew(pc))), f'{prefix}_kurt': float(np.nan_to_num(kurtosis(pc))),
        f'{prefix}_q05': q[0], f'{prefix}_q10': q[1], f'{prefix}_q25': q[2], f'{prefix}_q50': q[3], f'{prefix}_q75': q[4],
    }


@torch.no_grad()
def pair_features(d_img, r_img, rside, dside, m):
    import piq
    s, dense = {}, {}
    td, tr = to_t(d_img), to_t(r_img)
    # ---------------- pix: hand-crafted FR metrics (native resolution)
    s['pix_psnr'] = float(piq.psnr(td, tr, data_range=1.0).item())
    s['pix_ms_ssim'] = float(piq.multi_scale_ssim(td, tr, data_range=1.0).item())
    s['pix_fsim'] = float(piq.fsim(td, tr, data_range=1.0).item())
    s['pix_gmsd'] = float(piq.gmsd(td, tr, data_range=1.0).item())
    s['pix_mdsi'] = float(piq.mdsi(td, tr, data_range=1.0).item())
    s['pix_haarpsi'] = float(piq.haarpsi(td, tr, data_range=1.0).item())
    s['pix_vsi'] = float(piq.vsi(td, tr, data_range=1.0).item())
    s['pix_vif'] = float(piq.vif_p(td, tr, data_range=1.0).item())
    dg = np.asarray(d_img.convert('L'), dtype=np.float64)
    rg = np.asarray(r_img.convert('L'), dtype=np.float64)
    s['pix_ssim'] = float(sk_ssim(dg, rg, data_range=255))
    fd, fr = np.fft.fft2(dg), np.fft.fft2(rg)
    s['pix_fft_logmag'] = float(np.mean((np.log1p(np.abs(fd)) - np.log1p(np.abs(fr))) ** 2))
    s['pix_fft_phase'] = float(np.mean(np.angle(fd * np.conj(fr)) ** 2))
    # ---------------- dfr: learned perceptual FR metrics (no benchmark overlap)
    s['dfr_lpips_alex'] = float(m['lpips_alex'](td, tr).item())
    s['dfr_lpips_vgg'] = float(m['lpips_vgg'](td, tr).item())
    s['dfr_pieapp'] = float(m['pieapp'](td, tr).item())
    s['dfr_topiq_pipal'] = float(m['topiq_pipal'](td, tr).item())
    # ---------------- nr: NR priors on both images
    for k in ('musiq', 'clipiqa'):
        s[f'nr_{k}_d'] = dside[k]
        s[f'nr_{k}_r'] = rside[k]
        s[f'nr_{k}_diff'] = dside[k] - rside[k]
    # ---------------- clip: semantic distances + text-anchored drift
    for k in ('clipH', 'clipL'):
        zd, zr = dside[k], rside[k]
        s[f'clip_{k}_cos'] = float(zd @ zr)
        s[f'clip_{k}_l1'] = float(np.abs(zd - zr).sum())
        s[f'clip_{k}_l2'] = float(np.linalg.norm(zd - zr))
        dense[f'clip_{k}'] = np.concatenate([np.abs(zd - zr), zd * zr]).astype(np.float32)
    zd, zr = dside['clipH'], rside['clipH']
    s['clip_good_d'], s['clip_bad_d'] = float(zd @ m['t_good']), float(zd @ m['t_bad'])
    s['clip_drift_good'] = float((zd - zr) @ m['t_good'])
    s['clip_drift_bad'] = float((zd - zr) @ m['t_bad'])
    s['clip_drift_margin'] = s['clip_drift_good'] - s['clip_drift_bad']
    # ---------------- dino: global + patch-similarity distribution
    for sz in (224, 336):
        cd, cr = dside[f'dino_cls_{sz}'], rside[f'dino_cls_{sz}']
        pc = (dside[f'dino_patch_{sz}'] * rside[f'dino_patch_{sz}']).sum(-1)
        s[f'dino_cos_{sz}'] = float(cd @ cr)
        s[f'dino_l2_{sz}'] = float(np.linalg.norm(cd - cr))
        s.update({k: float(v) for k, v in patch_stats(pc, f'dino_p{sz}').items()})
        s[f'dino_gap_{sz}'] = s[f'dino_cos_{sz}'] - s[f'dino_p{sz}_min']
        dense[f'dino_cls_{sz}'] = np.concatenate([np.abs(cd - cr), cd * cr]).astype(np.float32)
        # sorted patch-similarity profile = empirical quantile function (position invariant)
        dense[f'dino_prof_{sz}'] = np.sort(pc).astype(np.float32)
    return s, dense


def load_rgb(path, max_dim=1024):
    img = Image.open(path).convert('RGB')
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.BICUBIC)
    return img
