"""Keep a laptop GPU cool: pause while it is hotter than GPU_MAX_TEMP (default 83 degrees C). Does not change any result."""
import os
import time
import subprocess

LIMIT = float(os.environ.get('GPU_MAX_TEMP', 83))
RESUME = float(os.environ.get('GPU_RESUME_TEMP', LIMIT - 5))  # once paused, wait until this much cooler
MAX_WAIT = float(os.environ.get('GPU_MAX_WAIT', 300))  # seconds per call


def _temp():
    q = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader'], capture_output=True, text=True, timeout=10)
    return float(q.stdout.split()[0])


def cooldown():
    try:
        if _temp() < LIMIT:
            return
        t0 = time.time()
        while time.time() - t0 < MAX_WAIT:
            time.sleep(5)
            if _temp() < RESUME:
                return
    except Exception:
        return
