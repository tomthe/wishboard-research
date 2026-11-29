"""Several training jobs share one GPU overnight: wait for memory instead of crashing."""
import subprocess
import time

import torch


def free_gb():
    """Free GPU memory in GB, asked from nvidia-smi so that no CUDA context is needed
    (creating one already fails when the card is completely full)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return float(out.split()[0]) / 1024
    except Exception:
        free, _ = torch.cuda.mem_get_info()
        return free / 2**30


def wait_for_gpu(min_free_gb, max_wait_s=8 * 3600, poll_s=30):
    """Block until the GPU has at least min_free_gb free (or max_wait_s passed)."""
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        if free_gb() >= min_free_gb:
            return
        time.sleep(poll_s)


def retry_on_oom(step_fn, tries=200, pause_s=20):
    """Run step_fn(); on a CUDA out-of-memory error free the cache, wait and try again."""
    for attempt in range(tries):
        try:
            return step_fn()
        except torch.OutOfMemoryError:
            if attempt == tries - 1:
                raise
            torch.cuda.empty_cache()
            time.sleep(pause_s)


def retry_io(fn, tries=20, pause_s=30):
    """Run fn(); if the network drive is briefly away (OSError), wait and try again."""
    for attempt in range(tries):
        try:
            return fn()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(pause_s)
