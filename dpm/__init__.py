"""dpm: generative control policies vs. action dimension (S0 shared pipeline)."""
import os
import torch

SEED_BASE = 100000  # project-wide seed floor (avoids project-1 ranges)

def setup_cpu(threads: int | None = None):
    """CPU-only guard used by all entry points. Threads <= 4; default 1 (env DPM_THREADS): on this
    shared, heavily loaded machine 4 torch threads were ~80x slower than 1 for these small MLPs."""
    threads = min(4, threads or int(os.environ.get("DPM_THREADS", "1")))
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    torch.set_num_threads(threads)
