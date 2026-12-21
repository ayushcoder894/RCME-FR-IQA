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


LOADERS = {'csiq': csiq, 'kadid10k': kadid10k, 'tid2013': tid2013, 'live': live, 'livem': livem}
