"""
src/utils/seed.py
-----------------
Deterministic seeding for numpy, Python random, and PyTorch (CPU + CUDA).

Usage:
    from src.utils.seed import set_seed
    set_seed(42)
"""

import random
import numpy as np


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across all relevant libraries.

    Args:
        seed: Integer seed value. Default is 42.
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)  # for multi-GPU
            # Ensure deterministic algorithms where possible
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        print(f"[seed] All seeds set to {seed} (torch CUDA available: {torch.cuda.is_available()})")
    except ImportError:
        print(f"[seed] torch not available - seeded random + numpy only (seed={seed})")
