# -*- coding: utf-8 -*-
"""
Configuration for stratigraphic interface depth modeling.

This module isolates all tunable hyperparameters and column names.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Immutable experiment configuration."""
    # Reproducibility
    seed: int = 42

    # Model / training
    patch: int = 20
    batch_size: int = 64
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 5e-5
    clip_norm: float = 3.0
    patience: int = 10

    # Output clipping (meters)
    clip_min: float = 0.0
    clip_max: float = 200.0

    # Supervised loss mixing
    rel_loss_alpha: float = 0.6  # alpha*SmoothL1 + (1-alpha)*relative error

    # Cross-fault consistency regularization
    cross_fault_lambda: float = 0.2

    # Boundary soft constraint
    boundary_lambda: float = 0.2
    boundary_cv: float = 0.2
    boundary_sigma_min: float = 0.1
    boundary_ring_width: int = 2
    boundary_batch_size: int = 128

    # Nearest-neighbor constraint distances
    boundary_max_search_px: int = 2
    boundary_direct_threshold_m: float = 60.0

    # Spatial-correlation regularization
    # Encourage nearby samples to have similar predictions, with distance decay.
    spatial_lambda: float = 0.20          # overall weight of spatial loss
    spatial_range_m: float = 50.0         # Gaussian decay length scale (meters)
    spatial_cutoff_m: float = 150.0       # beyond this distance, weight=0
    spatial_min_pairs: int = 8            # min valid pairs in-batch to activate loss

    # Fault-crossing gate for spatial loss
    # We dilate fault raster by this many pixels before line-crossing test.
    fault_block_buffer_px: int = 1

    # Data split
    train_ratio: float = 0.7

    # Borehole table fields
    borehole_x_col: str = "HOLE_NATE"
    borehole_y_col: str = "HOLE_NATN"
    soil_col: str = "soil_rock_depth"
    weather_col: str = "weather_solid_rock_depth"
    final_depth_col: str = "Final_Depth"

    # Geology one-hot encoding
    geology_field: str = "Main_Rock_"
    geology_unknown_name: str = "__unknown__"