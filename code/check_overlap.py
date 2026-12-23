"""Do two databases share reference photographs (also as crops or rescaled copies)?  python check_overlap.py [extra_db [targets]]
With extra_db (e.g. vclfer), only that database is compared with the four benchmarks, or with the comma-separated targets (e.g. pipal vclfer,livem).
For pipal all 200 references are compared, and those shared with KADID-10k are written to $RCME_STAGE8/pipal_overlap.json (default
results/exp/stage8), which datasets.pipal() reads to leave them out (before anything is extracted or scored).
SIFT matching with a RANSAC homography. TID2013 vs LIVE is the positive control: both contain Kodak photographs."""
import json
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import LOADERS
cv2.setNumThreads(3)
sift, bf = cv2.SIFT_create(800), cv2.BFMatcher()
D = {}
EXTRA = sys.argv[1] if len(sys.argv) > 1 else None
TARGETS = tuple(sys.argv[2].split(',')) if len(sys.argv) > 2 else ('kadid10k', 'live', 'csiq', 'tid2013')
for db in (TARGETS if EXTRA else ('live', 'csiq', 'tid2013', 'kadid10k')) + ((EXTRA,) if EXTRA else ()):
    D[db] = {os.path.basename(r): sift.detectAndCompute(cv2.imread(r, 0), None) for r in sorted({i['ref'] for i in LOADERS[db](*[True] * (db == 'pipal'))})}


def inliers(a, b):
    (ka, da), (kb, db_) = a, b
    if da is None or db_ is None or len(ka) < 8 or len(kb) < 8:
        return 0
    good = [m for m, n in bf.knnMatch(da, db_, k=2) if m.distance < 0.7 * n.distance]
    if len(good) < 8:
        return 0
    H, mask = cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in good]), np.float32([kb[m.trainIdx].pt for m in good]), cv2.RANSAC, 3.0)
    return int(mask.sum()) if mask is not None else 0


PAIRS = [(EXTRA, b) for b in TARGETS] if EXTRA else [('tid2013', 'live'), ('tid2013', 'kadid10k'), ('live', 'kadid10k'), ('csiq', 'kadid10k'), ('csiq', 'tid2013'), ('csiq', 'live')]
for a, b in PAIRS:
    best = sorted(((max((inliers(x, y), m) for m, y in D[b].items())) + (n,) for n, x in D[a].items()), reverse=True)
    print(f'{a:8s} vs {b:8s}: shared photographs (>= 25 consistent keypoints) {sum(k[0] >= 25 for k in best):2d}/{len(best)}   strongest {[(k[2], k[1], k[0]) for k in best[:3]]}', flush=True)
    if (a, b) == ('pipal', 'kadid10k'):
        out = os.path.join(os.environ.get('RCME_STAGE8', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'exp', 'stage8')), 'pipal_overlap.json')
        json.dump(dict(compared_with=b, n_compared=len(best), threshold=25, removed=sorted(os.path.splitext(k[2])[0] for k in best if k[0] >= 25),
                       pairs=[dict(pipal=k[2], kadid10k=k[1], keypoints=k[0]) for k in best if k[0] >= 25],
                       strongest=[dict(pipal=k[2], kadid10k=k[1], keypoints=k[0]) for k in best[:10]],
                       without_descriptors=sorted(n for n, x in D[a].items() if len(x[0]) < 8)), open(out + '.tmp', 'w'), indent=1)
        os.replace(out + '.tmp', out)
        print('wrote', out, flush=True)
