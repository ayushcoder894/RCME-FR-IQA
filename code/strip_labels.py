"""Keeps subjective scores that may not be redistributed out of the repository (VCL@FER; LIVE Multiply Distorted, for which we found no licence text):
python code/strip_labels.py            write the shareable copies of results/exp/[seeds10/]preds/*<db>*.npz to preds/nolabels/
python code/strip_labels.py --labels   build results/labels/<db>.npz from your own copies in data/vclfer/vcl_fer and data/livem (one of them is enough)
python code/strip_labels.py --check    exit 1 if a file that git tracks or would add contains these scores (run before every git add)

run_exp.py stores the training and test scores (ytr, yte) next to the predictions. For the databases in DBS these originals and
results/labels/<db>.npz stay on the local disk and are listed in .gitignore; no original is changed. The copies in preds/nolabels/ hold everything
except the score arrays. shared() returns the original where it exists and the copy otherwise, so that the readers work in a clone.
--labels first writes data/vclfer/vclfer_mos.csv (read by datasets.py) if it is missing. It uses mos_mean.mat of the database, whose 552 rows are
ordered by distortion (AWGN, BLU, J2K, JPG), then reference, then level; an existing CSV is only read. No picture or feature is needed.
--check looks for five consecutive numbers that are scores (either sign, also rounded to three decimals) in npz arrays and text files; a file of
results/ in another format is reported because it cannot be checked. It does not recognise rescaled or more coarsely rounded scores. It needs results/labels/<db>.npz and skips a database without it, with a message."""
import glob
import os
import re
import subprocess
import sys

import numpy as np

ROOT = os.environ.get('RCME_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DBS = ('vclfer', 'livem', 'pipal')
SCORES = ('y', 'ytr', 'yte')
TEXT = ('.json', '.jsonl', '.csv', '.txt', '.log', '.md', '.tex', '.py', '.sh', '')


def shared(path):
    """The file itself if it exists, else its copy without scores in nolabels/ next to it."""
    return path if os.path.exists(path) else os.path.join(os.path.dirname(path), 'nolabels', os.path.basename(path))


def label_file(db):
    return os.path.join(ROOT, 'results', 'labels', f'{db}.npz')


def strip():
    n = 0
    for f in sorted(f for d in ('preds', 'seeds10/preds') for db in DBS for f in glob.glob(os.path.join(ROOT, 'results', 'exp', d, f'*{db}*.npz'))):
        with np.load(f, allow_pickle=False) as z:
            q = {k: z[k] for k in z.files}
        out = os.path.join(os.path.dirname(f), 'nolabels', os.path.basename(f))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out + '.tmp.npz', **{k: v for k, v in q.items() if k not in SCORES})
        os.replace(out + '.tmp.npz', out)
        n += 1
    print(f'{n} files written without {", ".join(SCORES)}')


def make_labels():
    """Same content as results/labels/<db>.npz of the other databases, in the row order of datasets.py."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from datasets import DATA, LOADERS
    root = os.path.join(DATA, 'vclfer')
    csv = os.path.join(root, 'vclfer_mos.csv')
    if os.path.isdir(root) and not os.path.exists(csv):
        from scipy.io import loadmat
        mos = loadmat(os.path.join(root, 'vcl_fer', 'mos_mean.mat'))['mos'].ravel()
        rows = [(f'IMG_{i:02d}_{t}_{k}.{e}', f'IMG_{i:02d}.bmp') for t, e in (('AWGN', 'bmp'), ('BLU', 'bmp'), ('J2K', 'bmp'), ('JPG', 'jpg'))
                for i in range(1, 24) for k in range(1, 7)]
        assert len(mos) == len(rows) == 552
        with open(csv, 'w') as h:
            h.write('\n'.join(['dist,ref,mos'] + [f'{d},{r},{m!r}' for (d, r), m in zip(rows, mos.tolist())]) + '\n')
        print('wrote', csv)
    for db in DBS:
        if not os.path.isdir(os.path.join(DATA, db)):
            print(f'{db}: no folder {os.path.join(DATA, db)}, skipped')
            continue
        it = LOADERS[db]()
        np.savez_compressed(label_file(db), y=np.array([i['score'] for i in it]), dtype=np.array([i['dtype'] for i in it]),
                            groups=np.array([i['ref_id'] for i in it]), files=np.array([os.path.basename(i['dist']) for i in it]))
        print(f'wrote {label_file(db)} ({len(it)} images; ignored by git, do not redistribute)')


def run_of_scores(v, y):
    """True if five consecutive numbers of v are scores, at least three of them different (y sorted, absolute values)."""
    v = np.abs(np.asarray(v, float).ravel())
    if len(v) < 5:
        return False
    i = np.clip(np.searchsorted(y, v), 1, len(y) - 1)
    hit = np.minimum(np.abs(v - y[i]), np.abs(v - y[i - 1])) < 6e-4
    k = np.flatnonzero(np.convolve(hit, np.ones(5), 'valid') == 5)
    return any(len(set(np.round(v[j:j + 5], 4))) >= 3 for j in k)


def check():
    Y, bad, n = {}, [], 0
    for db in DBS:
        if os.path.exists(label_file(db)):
            with np.load(label_file(db), allow_pickle=False) as z:
                Y[db] = np.sort(np.abs(z['y']))
        else:
            print(f'{db}: no {os.path.relpath(label_file(db), ROOT)}, only file and array names are checked')
    files = subprocess.run(['git', '-C', ROOT, 'ls-files', '-z', '-c', '-o', '--exclude-standard'], capture_output=True, check=True).stdout.decode().split('\0')
    for f in sorted({f for f in files if f}):
        p, b = os.path.join(ROOT, f), os.path.basename(f)
        if not os.path.exists(p):
            continue
        n += 1
        if b in [f'{db}.npz' for db in DBS] or b == 'vclfer_mos.csv':
            bad.append(f'{f}: score file')
        if f.endswith('.npz'):
            with np.load(p, allow_pickle=False) as z:
                if any(db in b for db in DBS) and set(z.files) & set(SCORES):
                    bad.append(f'{f}: array {sorted(set(z.files) & set(SCORES))}')
                for k in z.files:
                    a = z[k]
                    if a.dtype.kind == 'f':
                        bad += [f'{f}: values of {k} are scores of {db}' for db, y in Y.items() if run_of_scores(a, y) or a.ndim > 1 and run_of_scores(a.T, y)]
        elif os.path.splitext(b)[1] in TEXT:
            v = [float(x) for x in re.findall(r'(?<![\w.])-?\d+\.\d+(?:[eE][-+]?\d+)?', open(p, encoding='utf-8', errors='replace').read())]
            bad += [f'{f}: scores of {db}' for db, y in Y.items() if run_of_scores(v, y)]
        elif f.startswith('results/'):
            bad.append(f'{f}: format not checked')
    print('\n'.join(bad) or f'OK: no protected score in {n} files')
    return bool(bad)


if __name__ == '__main__':
    mode = sys.argv[1:] or ['']
    if mode == ['--check']:
        sys.exit(check())
    if mode not in ([''], ['--labels']):
        sys.exit(__doc__)
    strip() if mode == [''] else make_labels()
