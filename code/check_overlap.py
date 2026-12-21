"""Do two databases share reference photographs (also as crops or rescaled copies)?  python check_overlap.py
SIFT matching with a RANSAC homography. TID2013 vs LIVE is the positive control: both contain Kodak photographs."""
import os
import sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from datasets import LOADERS
cv2.setNumThreads(3)
sift, bf = cv2.SIFT_create(800), cv2.BFMatcher()
D = {}
for db in ('live', 'csiq', 'tid2013', 'kadid10k'):
    D[db] = {os.path.basename(r): sift.detectAndCompute(cv2.imread(r, 0), None) for r in sorted({i['ref'] for i in LOADERS[db]()})}


def inliers(a, b):
    (ka, da), (kb, db_) = a, b
    if da is None or db_ is None or len(ka) < 8 or len(kb) < 8:
        return 0
    good = [m for m, n in bf.knnMatch(da, db_, k=2) if m.distance < 0.7 * n.distance]
    if len(good) < 8:
        return 0
    H, mask = cv2.findHomography(np.float32([ka[m.queryIdx].pt for m in good]), np.float32([kb[m.trainIdx].pt for m in good]), cv2.RANSAC, 3.0)
    return int(mask.sum()) if mask is not None else 0


for a, b in (('tid2013', 'live'), ('tid2013', 'kadid10k'), ('live', 'kadid10k'), ('csiq', 'kadid10k'), ('csiq', 'tid2013'), ('csiq', 'live')):
    best = sorted(((max((inliers(x, y), m) for m, y in D[b].items())) + (n,) for n, x in D[a].items()), reverse=True)
    print(f'{a:8s} vs {b:8s}: shared photographs (>= 25 consistent keypoints) {sum(k[0] >= 25 for k in best):2d}/{len(best)}   strongest {[(k[2], k[1], k[0]) for k in best[:3]]}', flush=True)
