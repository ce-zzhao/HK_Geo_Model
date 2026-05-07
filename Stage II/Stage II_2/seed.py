# -*- coding: utf-8 -*-
"""
Reproducibility utilities.
"""

from __future__ import annotations

import random
import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)