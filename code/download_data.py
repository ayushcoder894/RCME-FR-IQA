import os, sys, tarfile, time
from huggingface_hub import hf_hub_download
RAW = sys.argv[1]
OUT = sys.argv[2]
for fn in ['csiq.tgz', 'live.tgz', 'tid2013.tgz', 'kadid10k.tgz']:
    t = time.time()
    p = hf_hub_download('chaofengc/IQA-PyTorch-Datasets', fn, repo_type='dataset', local_dir=RAW)
    print('downloaded', fn, round(time.time() - t), 's', flush=True)
    with tarfile.open(p) as tf:
        tf.extractall(OUT, filter='data')
    print('extracted', fn, flush=True)
print('ALL DONE')
