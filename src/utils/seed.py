"""
Reproducibility helpers – call set_seed() before any randomised operation.
"""

import os
import random
import numpy as np
import torch
from src.config import SEED


def set_seed(seed: int = SEED) -> None:
    """Seed all relevant RNGs for reproducible results."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Make cuDNN deterministic (slight speed cost)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
