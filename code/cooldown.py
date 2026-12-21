"""Keep a laptop GPU cool: pause while it is hotter than GPU_MAX_TEMP (default 83 degrees C). Does not change any result."""
import os
import time
import subprocess

LIMIT = float(os.environ.get('GPU_MAX_TEMP', 83))


def cooldown():
    for _ in range(40):  # at most two minutes per call
        try:
            q = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
            if float(q.stdout.split()[0]) < LIMIT:
                return
        except Exception:
            return
        time.sleep(3)
