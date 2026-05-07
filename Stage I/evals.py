# -*- coding: utf-8 -*-
"""
Evaluation utilities for borehole supervision and boundary constraints.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from sklearn.metrics import mean_squared_error, r2_score
from torch.utils.data import DataLoader

from datasets import BoundaryConstraintDataset


@torch.no_grad()
def evaluate_boreholes(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    """Compute RMSE and R2 for the available borehole labels."""
    model.eval()
    preds_soil, preds_weather = [], []
    labels_soil, labels_weather = [], []

    for xb, yb, masks, _ in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        masks = masks.to(device)

        out = model(xb)

        m_soil = masks[:, 0] > 0
        m_weather = masks[:, 1] > 0

        if m_soil.any():
            preds_soil.append(out[m_soil, 0].cpu().numpy())
            labels_soil.append(yb[m_soil, 0].cpu().numpy())
        if m_weather.any():
            preds_weather.append(out[m_weather, 1].cpu().numpy())
            labels_weather.append(yb[m_weather, 1].cpu().numpy())

    metrics: Dict[str, float] = {}
    if preds_soil:
        p = np.concatenate(preds_soil)
        l = np.concatenate(labels_soil)
        metrics["rmse_soil"] = float(np.sqrt(mean_squared_error(l, p)))
        metrics["r2_soil"] = float(r2_score(l, p))

    if preds_weather:
        p = np.concatenate(preds_weather)
        l = np.concatenate(labels_weather)
        metrics["rmse_weather"] = float(np.sqrt(mean_squared_error(l, p)))
        metrics["r2_weather"] = float(r2_score(l, p))

    return metrics


@torch.no_grad()
def evaluate_boundary_constraint(
    model: torch.nn.Module,
    dataset: Optional[BoundaryConstraintDataset],
    device: torch.device,
    batch_size: int,
) -> Dict[str, float]:
    """Evaluate soil-rock predictions on boundary constraint samples."""
    if dataset is None or len(dataset) == 0:
        return {}

    loader = DataLoader(dataset, batch_size=min(batch_size, len(dataset)), shuffle=False, drop_last=False)

    preds, targets = [], []
    model.eval()

    for xb, yb, _ in loader:
        xb = xb.to(device)
        preds.append(model(xb)[:, 0].cpu().numpy())
        targets.append(yb.numpy())

    preds = np.concatenate(preds)
    targets = np.concatenate(targets)

    return {
        "rmse": float(np.sqrt(mean_squared_error(targets, preds))),
        "r2": float(r2_score(targets, preds)),
    }