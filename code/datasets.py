"""Benchmark loaders. Every loader returns a list of dicts with keys
dist, ref, ref_id, score (higher = better quality), dtype (distortion type)."""
import os
import re
import numpy as np

ROOT = os.environ.get('RCME_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
DATA = os.environ.get('IQA_DATA', os.path.join(ROOT, 'data'))


def csiq():
    root = os.path.join(DATA, 'CSIQ')
    items = []
    for line in open(os.path.join(root, 'csiq_label.txt')):
        name, dmos = line.split()
        ref_id, dtype = name.split('.')[0], name.split('.')[1]
        items.append(dict(dist=os.path.join(root, 'dst_imgs', name), ref=os.path.join(root, 'src_imgs', ref_id + '.png'),
                          ref_id=ref_id, score=-float(dmos), dtype=dtype.lower()))
    return items


def kadid10k():
    root = os.path.join(DATA, 'kadid10k')
    import pandas as pd
    df = pd.read_csv(os.path.join(root, 'dmos.csv'))
    items = []
    for _, r in df.iterrows():
        items.append(dict(dist=os.path.join(root, 'images', r['dist_img']), ref=os.path.join(root, 'images', r['ref_img']),
                          ref_id=r['ref_img'].split('.')[0], score=float(r['dmos']),
                          dtype='kadid_' + r['dist_img'].split('_')[1]))
    return items


def tid2013():
    root = os.path.join(DATA, 'tid2013')
    items = []
    for line in open(os.path.join(root, 'mos_with_names.txt')):
        mos, name = line.split()
        m = re.match(r'i(\d+)_(\d+)_(\d+)', name.lower())
        ref_num, dt = m.group(1), m.group(2)
        ref = os.path.join(root, 'reference_images', f'I{ref_num}.BMP')
        if not os.path.exists(ref):
            ref = os.path.join(root, 'reference_images', f'i{ref_num}.bmp')
        items.append(dict(dist=os.path.join(root, 'distorted_images', name), ref=ref, ref_id='I' + ref_num,
                          score=float(mos), dtype='tid_' + dt))
    return items


def live():
    """LIVE IQA Release 2: dmos with refnames from the .mat files."""
    import scipy.io as sio
    root = os.path.join(DATA, 'LIVEIQA_release2')
    dmos = sio.loadmat(os.path.join(root, 'dmos_realigned.mat'))
    d, orgs = dmos['dmos_new'][0], dmos['orgs'][0]
    refnames = [x[0] for x in sio.loadmat(os.path.join(root, 'refnames_all.mat'))['refnames_all'][0]]
    folders = [('jp2k', 227), ('jpeg', 233), ('wn', 174), ('gblur', 174), ('fastfading', 174)]
    items, idx = [], 0
    for folder, n in folders:
        for i in range(1, n + 1):
            if orgs[idx] == 0:  # skip pristine copies
                items.append(dict(dist=os.path.join(root, folder, f'img{i}.bmp'), ref=os.path.join(root, 'refimgs', refnames[idx]),
                                  ref_id=refnames[idx].split('.')[0], score=-float(d[idx]), dtype=folder))
            idx += 1
    return items


def livem():
    """LIVE Multiply Distorted database (blur + JPEG, blur + noise). Used only to take development decisions, never as a benchmark.
    The reference "wheel" is left out because KADID-10k contains the same photograph."""
    import scipy.io as sio
    items = []
    for part, folder in (('Part 1', 'blurjpeg'), ('Part 2', 'blurnoise')):
        root = os.path.join(DATA, 'livem', part)
        m, q = sio.loadmat(os.path.join(root, 'Imagelists.mat')), sio.loadmat(os.path.join(root, 'Scores.mat'))['DMOSscores'].ravel()
        refs, dist = [str(x[0][0]) for x in m['refimgs']], [str(x[0][0]) for x in m['distimgs']]
        for n, r, v in zip(dist, m['ref4dist'].ravel(), q):
            items.append(dict(dist=os.path.join(root, folder, n), ref=os.path.join(root, folder, refs[r - 1]), ref_id=refs[r - 1].split('.')[0],
                              score=-float(v), dtype=folder))
    return [i for i in items if i['ref_id'] != 'wheel']


def vclfer():
    """VCL@FER (Zaric et al., Automatika 2012): 23 references, 552 distorted images (JPEG, JPEG2000, white noise, blur), MOS.
    Used only as an untouched test database. data/vclfer/vclfer_mos.csv lists image, reference and MOS (from the 'mean' sheet of
    the distributed results.xls). The images may not be redistributed: download them from http://www.vcl.fer.hr/quality/vclfer.html."""
    root = os.path.join(DATA, 'vclfer')
    items = []
    for line in open(os.path.join(root, 'vclfer_mos.csv')).read().split('\n')[1:]:
        if not line:
            continue
        dist, ref, mos = line.split(',')
        items.append(dict(dist=os.path.join(root, 'vcl_fer', dist), ref=os.path.join(root, 'vcl_fer', ref), ref_id=ref.split('.')[0],
                          score=float(mos), dtype=dist.split('_')[2].lower()))
    return items


def pipal(full=False):
    """PIPAL (Gu et al., ECCV 2020), public training part: 200 references, 23,200 distorted images of 288 x 288, Elo scores (the winner of a
    comparison gains points, so higher = better; pyiqa also lists it with lower_better: false). Used only as a transfer target (E12), scored
    once. The scores may not be redistributed. The distortion family is the first code of the file name <ref>_<family>_<number>.bmp: pipal_00
    to pipal_06, names in cross_pipal.py. The Val_ files of the archive are not used.
    full=True: everything. Otherwise two files in $RCME_STAGE8 (default results/exp/stage8) are applied, if they exist: pipal_overlap.json
    (check_overlap.py; references shared with KADID-10k are dropped) and then pipal_decision.json (cross_pipal.py time; if it says so, only
    the first 100 of RandomState(0).permutation(sorted(references)) are kept)."""
    import json
    root = os.path.join(DATA, 'PIPAL')
    refs = sorted(f[:-4] for f in os.listdir(os.path.join(root, 'Train_Label')) if f.endswith('.txt'))
    for name in () if full else ('pipal_overlap.json', 'pipal_decision.json'):
        path = os.path.join(os.environ.get('RCME_STAGE8', os.path.join(ROOT, 'results', 'exp', 'stage8')), name)
        rule = json.load(open(path)) if os.path.exists(path) else {}
        refs = [r for r in refs if r not in rule.get('removed', [])]
        if rule.get('subsample'):
            refs = sorted(np.random.RandomState(0).permutation(refs)[:100].tolist())
    items = []
    for r in refs:
        for line in open(os.path.join(root, 'Train_Label', r + '.txt')).read().split():
            name, elo = line.split(',')
            items.append(dict(dist=os.path.join(root, 'Dist_Imgs', name), ref=os.path.join(root, 'Train_Ref', r + '.bmp'), ref_id=r,
                              score=float(elo), dtype='pipal_' + name.split('_')[1]))
    return items


def cid22():
    """CID22 (Sneyers et al., Cloudinary), validation set, CC BY-SA 4.0: 49 references, 4,292 compressed images. Score: MCOS, the opinion score on one
    scale for all references (higher = better). The rows of the references themselves are left out. Used only in the final test F12."""
    import csv
    root = os.path.join(DATA, 'cid22', 'CID22_validation_set')
    with open(os.path.join(root, 'CID22_validation_set.csv'), encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['encoder'] != 'Reference']
    return [dict(dist=os.path.join(root, *r['distorted_img'].split('/')), ref=os.path.join(root, *r['reference_img'].split('/')),
                 ref_id=os.path.splitext(os.path.basename(r['reference_img']))[0], score=float(r['MCOS']), dtype=r['encoder'].lower()) for r in rows]


def cidiq():
    """CID:IQ (Liu, Pedersen and Hardeberg, ICISP 2014; Zenodo 17376246), CC BY 4.0: 23 references, 690 images, six distortions at five levels. The rows of
    the rating files follow RunMetrics.m of the authors: folder by folder, file names in order. Score: each of the two viewing distances (50 and 100 cm)
    standardised, then averaged. Used only in the final test F12."""
    import scipy.io as sio
    root = os.path.join(DATA, 'cidiq')
    z = [(m - m.mean()) / m.std() for m in (sio.loadmat(os.path.join(root, f'{k}.mat'))[k].ravel().astype(float) for k in ('MOS50', 'MOS100'))]
    top = os.path.join(root, 'Images', 'Reproduction')
    files = [(d, f) for d in sorted(os.listdir(top)) for f in sorted(os.listdir(os.path.join(top, d))) if f.lower().endswith('.bmp')]
    assert len(files) == len(z[0]) == len(z[1]) == 690
    return [dict(dist=os.path.join(top, d, f), ref=os.path.join(root, 'Images', 'Original', f[:7] + '.bmp'), ref_id=f[:7], score=float(v), dtype=d[2:].lower())
            for (d, f), v in zip(files, (z[0] + z[1]) / 2)]


LOADERS = {'csiq': csiq, 'kadid10k': kadid10k, 'tid2013': tid2013, 'live': live, 'livem': livem, 'vclfer': vclfer, 'pipal': pipal, 'cid22': cid22, 'cidiq': cidiq}
