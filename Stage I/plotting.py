# -*- coding: utf-8 -*-
"""
Plotting utilities.

This module provides a borehole validation scatter plot for the two predicted
interfaces.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader


@torch.no_grad()
def scatter_plot(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    titles: Tuple[str, str] = ("Soil–Rock Depth", "Weathered–Bedrock Depth"),
) -> None:
    """Scatter plot of predicted vs. true depths for borehole validation samples."""
    model.eval()
    preds = [[], []]
    labels = [[], []]

    for xb, yb, masks, _ in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        masks = masks.to(device)

        out = model(xb)

        for i in range(2):
            m = masks[:, i] > 0
            if m.any():
                preds[i].append(out[m, i].cpu().numpy())
                labels[i].append(yb[m, i].cpu().numpy())

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for i, ax in enumerate(axes):
        if preds[i]:
            p = np.concatenate(preds[i])
            l = np.concatenate(labels[i])
            ax.scatter(l, p, alpha=0.35, edgecolor="none", label="CNN prediction")
            mn, mx = float(min(l.min(), p.min())), float(max(l.max(), p.max()))
            ax.plot([mn, mx], [mn, mx], "r--", linewidth=1)
            ax.set_xlabel("True depth (m)")
            ax.set_ylabel("Predicted depth (m)")
            ax.set_title(titles[i])
            ax.grid(alpha=0.3)
            ax.legend()
        else:
            ax.set_title(f"{titles[i]} (no valid labels)")
            ax.axis("off")

    plt.tight_layout()
    plt.show()