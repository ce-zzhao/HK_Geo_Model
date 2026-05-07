# -*- coding: utf-8 -*-
"""
Experiment configuration for fill/colluvium interface depth regression.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Config:
    """Immutable configuration for training and inference."""
    # Reproducibility
    seed: int = 42

    # Patch-based training
    patch: int = 20

    # Optimization
    batch_size: int = 64
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 5e-5
    clip_norm: float = 3.0
    patience: int = 10

    # Numerical stability range for predictions
    clip_min: float = 0.0
    clip_max: float = 200.0

    # Loss weights
    rel_loss_alpha: float = 0.6      # supervised = alpha*SmoothL1 + (1-alpha)*relative abs error
    cross_fault_lambda: float = 0.2  # cross-fault consistency
    ord_lambda: float = 0.3          # soft inequality penalty for y_hat <= upper depth

    # Spatial-correlation regularization
    spatial_lambda: float = 0.20     # overall weight
    spatial_range_m: float = 50.0    # Gaussian decay length (meters)
    spatial_cutoff_m: float = 150.0  # max pair distance considered
    spatial_min_pairs: int = 8       # min valid pairs in-batch to activate

    # Fault-crossing gate for spatial loss
    fault_block_buffer_px: int = 1   # dilate fault mask by N pixels

    # Data split
    train_ratio: float = 0.7

    # Post-processing: engineering-condition mask values (set to NoData)
    condition_mask_values: Tuple[int, ...] = (1, 2)
