# -*- coding: utf-8 -*-
"""
Experiment configuration for stratigraphic condition classification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Config:
    """Immutable experiment configuration."""
    # Reproducibility
    seed: int = 42

    patch: int = 20

    # Optimization
    batch_size: int = 64
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 5e-5
    clip_norm: float = 3.0
    patience: int = 10

    # Classes (raw values stored in rasters/tables)
    class_values: Tuple[int, int, int] = (1, 2, 3)

    # Cross-fault consistency regularization
    cross_fault_lambda: float = 0.2

    # Spatial-correlation regularization (classification)
    spatial_lambda: float = 0.20
    spatial_range_m: float = 50.0
    spatial_cutoff_m: float = 150.0
    spatial_min_pairs: int = 8

    # Fault-crossing gate for spatial loss
    fault_block_buffer_px: int = 1

    # Data split
    train_ratio: float = 0.7