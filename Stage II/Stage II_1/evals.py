# -*- coding: utf-8 -*-
"""
Evaluation utilities for the condition classifier.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate_classifier(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: torch.nn.Module,
) -> Dict[str, float]:
    """Compute cross-entropy loss, accuracy, and macro-F1 on a data loader."""
    model.eval()

    all_labels: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []
    losses: List[float] = []

    for xb, yb, _ in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        logits = model(xb)
        loss = criterion(logits, yb)
        losses.append(float(loss.item()))

        pred = torch.argmax(logits, dim=1)
        all_labels.append(yb.cpu().numpy())
        all_preds.append(pred.cpu().numpy())

    if not all_preds:
        return {}

    labels = np.concatenate(all_labels)
    preds = np.concatenate(all_preds)

    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
    }