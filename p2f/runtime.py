"""Deterministic execution."""

import os
import random
import sys

import numpy as np
import torch


DETERMINISM_ENV = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}


def ensure_deterministic_environment(seed):
    """Re-execute the interpreter once if hash seeding / cuBLAS are not fixed.

    ``PYTHONHASHSEED`` only takes effect at interpreter start-up and the cuBLAS
    workspace must be configured before CUDA initializes.
    """
    expected = {**DETERMINISM_ENV, "PYTHONHASHSEED": str(seed)}
    if all(os.environ.get(key) == value for key, value in expected.items()):
        return
    if os.environ.get("P2F_REEXEC") == "1":
        raise RuntimeError(f"Could not configure the deterministic environment: {expected}")
    os.environ.update(expected, P2F_REEXEC="1")
    os.execv(sys.executable, [sys.executable, *sys.argv])


def configure_determinism(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
