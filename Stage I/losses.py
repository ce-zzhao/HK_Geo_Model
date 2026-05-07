# -*- coding: utf-8 -*-
"""
Loss functions used during training.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

CRITERION_ABS = nn.SmoothL1Loss(reduction="none")


def compute_supervised_loss(
    pred: torch.Tensor,
    y: torch.Tensor,
    masks: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """
    Masked two-target supervised loss.

    The loss is a convex combination of SmoothL1 and a relative error term:
        loss = alpha * SmoothL1 + (1-alpha) * |pred-y|/max(y,1)

    Parameters
    ----------
    pred : (B, 2)
    y : (B, 2)
    masks : (B, 2)
    alpha : float

    Returns
    -------
    torch.Tensor
        Scalar loss.
    """
    loss_abs = CRITERION_ABS(pred, y)
    denom = torch.clamp(y, min=1.0)
    loss_rel = torch.abs(pred - y) / (denom + 1e-3)

    loss = alpha * loss_abs + (1.0 - alpha) * loss_rel
    loss = loss * masks

    sup_count = torch.clamp(masks.sum(), min=1.0)
    return loss.sum() / sup_count


def compute_boundary_loss(
    pred_soil: torch.Tensor,
    target: torch.Tensor,
    quality: torch.Tensor,
    cv: float,
    sigma_min: float,
) -> torch.Tensor:
    """
    Quality-weighted normalized squared residual for boundary constraints.

    sigma = max(cv*target, sigma_min)
    loss = mean( quality * ((pred-target)/sigma)^2 )
    """
    target = torch.clamp(target, min=1.0)
    sigma = torch.clamp(cv * target, min=sigma_min)
    residual = (pred_soil - target) / sigma
    return (quality * (residual ** 2)).mean()


def compute_cross_fault_consistency_loss(
    pred_full: torch.Tensor,     # (B, 2)
    pred_masked: torch.Tensor,   # (B, 2)
    same_masks: torch.Tensor,    # (B, 1, H, W)
) -> torch.Tensor:
    """
    Cross-fault consistency loss.

    We run the model twice:
      - pred_full   = model(x)
      - pred_masked = model(x * same_side_mask)

    The same_side_mask is obtained by flood-fill from patch center without
    crossing fault pixels. If the mask is all-ones, the patch is effectively
    not split by faults; in that case we do not apply this penalty.

    Returns
    -------
    torch.Tensor
        Scalar loss (SmoothL1) averaged over samples that have faults in patch.
    """
    if same_masks.ndim != 4:
        raise ValueError(f"same_masks must be (B,1,H,W), got shape {tuple(same_masks.shape)}")
    if pred_full.shape != pred_masked.shape:
        raise ValueError(f"pred_full and pred_masked must have same shape, got {pred_full.shape} vs {pred_masked.shape}")

    # Activate only when the connectivity mask is not all-ones (i.e., patch split by a fault)
    has_fault = (same_masks.view(same_masks.size(0), -1).amin(dim=1) < 0.5).to(pred_full.dtype)  # (B,)

    # SmoothL1 per target, then mean over 2 targets -> per-sample
    per_target = CRITERION_ABS(pred_full, pred_masked)  # (B, 2)
    per_sample = per_target.mean(dim=1)                 # (B,)

    denom = torch.clamp(has_fault.sum(), min=1.0)
    return (per_sample * has_fault).sum() / denom


def compute_spatial_correlation_loss(
    pred: torch.Tensor,          # (B, 2)
    masks: torch.Tensor,         # (B, 2), label-valid masks
    rc: torch.Tensor,            # (B, 2), [row, col] in pixel indices
    pixel_size_x: float,         # meter per col
    pixel_size_y: float,         # meter per row
    range_m: float,              # Gaussian decay length
    cutoff_m: float,             # max distance to consider
    min_pairs: int = 1,
    pair_allow: Optional[torch.Tensor] = None,   # (B, B), bool, True=allow pair
) -> torch.Tensor:
    """
    Distance-decay spatial correlation regularization.

    For each target separately (soil/weather), among samples with valid labels:
      w_ij = exp( - d_ij^2 / (2*range_m^2) ) if d_ij <= cutoff_m else 0
      loss = weighted mean SmoothL1( pred_i - pred_j, 0 )

    If pair_allow is provided, it gates sample pairs globally (e.g. line crossing
    fault -> False):
      w_ij = w_ij * pair_allow_ij
    """
    if pred.ndim != 2 or pred.size(1) != 2:
        raise ValueError(f"pred must be (B,2), got {tuple(pred.shape)}")
    if masks.shape != pred.shape:
        raise ValueError(f"masks must have same shape as pred, got {tuple(masks.shape)} vs {tuple(pred.shape)}")
    if rc.ndim != 2 or rc.size(1) != 2:
        raise ValueError(f"rc must be (B,2), got {tuple(rc.shape)}")
    if pair_allow is not None:
        if pair_allow.ndim != 2 or pair_allow.size(0) != pred.size(0) or pair_allow.size(1) != pred.size(0):
            raise ValueError(f"pair_allow must be (B,B), got {tuple(pair_allow.shape)} for B={pred.size(0)}")

    device = pred.device
    dtype = pred.dtype
    eps = torch.tensor(1e-6, device=device, dtype=dtype)

    if pair_allow is not None:
        pair_allow = pair_allow.to(device=device)

    range_m = max(float(range_m), 1.0)
    cutoff_m = max(float(cutoff_m), 1.0)

    total = torch.tensor(0.0, device=device, dtype=dtype)
    n_terms = 0

    for t in range(2):
        valid = masks[:, t] > 0.5
        if valid.sum() < 2:
            continue

        p = pred[valid, t]           # (N,)
        rc_t = rc[valid]             # (N, 2)

        rr = rc_t[:, 0]
        cc = rc_t[:, 1]

        dr_m = (rr[:, None] - rr[None, :]) * float(pixel_size_y)
        dc_m = (cc[:, None] - cc[None, :]) * float(pixel_size_x)
        dist = torch.sqrt(dr_m * dr_m + dc_m * dc_m + eps)   # (N, N)

        w = torch.exp(-0.5 * (dist / range_m) ** 2)
        w = w * (dist <= cutoff_m).to(dtype)

        if pair_allow is not None:
            idx = torch.where(valid)[0]
            pa = pair_allow.index_select(0, idx).index_select(1, idx).to(dtype)
            w = w * pa

        # use only upper triangular pairs (i<j), remove diagonal
        tri = torch.triu(torch.ones_like(w, dtype=torch.bool), diagonal=1)
        w = w * tri.to(dtype)

        n_pairs = int((w > 0).sum().item())
        if n_pairs < min_pairs:
            continue

        diff = p[:, None] - p[None, :]
        pair_loss = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none")

        loss_t = (w * pair_loss).sum() / (w.sum() + eps)
        total = total + loss_t
        n_terms += 1

    if n_terms == 0:
        return torch.tensor(0.0, device=device, dtype=dtype)

    return total / float(n_terms)