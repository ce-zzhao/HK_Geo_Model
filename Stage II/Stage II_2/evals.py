# -*- coding: utf-8 -*-
"""
Evaluation utilities for regression.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate_regressor(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    clip_min: float,
    clip_max: float,
) -> Dict[str, float]:
    """Compute RMSE and R2 using only samples with y_mask=1."""
    model.eval()
    preds: List[np.ndarray] = []
    labels: List[np.ndarray] = []

    for xb, yb, y_mask, _, _, _ in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        y_mask = y_mask.to(device)

        out = torch.clamp(model(xb), min=clip_min, max=clip_max)
        valid = y_mask[:, 0] > 0

        if valid.any():
            preds.append(out[valid, 0].cpu().numpy())
            labels.append(yb[valid, 0].cpu().numpy())

    if not preds:
        return {}

    p = np.concatenate(preds)
    y = np.concatenate(labels)

    rmse = float(np.sqrt(mean_squared_error(y, p)))
    r2 = float(r2_score(y, p))
    return {"rmse_fill": rmse, "r2_fill": r2}