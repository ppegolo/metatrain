import importlib.util

import torch


# the fast path runs Triton kernels on CUDA devices
collect_ignore_glob = []
if not torch.cuda.is_available() or importlib.util.find_spec("triton") is None:
    collect_ignore_glob.append("test_fast_*.py")
