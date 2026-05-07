# -*- coding: utf-8 -*-
"""
Loss functions for fill/colluvium interface depth regression.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def supervised_regression_loss(
    pred: torch.Tensor,         # (B,1)
    y: torch.Tensor,            # (B,1)
    y_mask: torch.Tensor,       # (B,1)
    *,
    clip_min: float,
    clip_max: float,
    rel_alpha: float,
    smooth_l1: nn.Module,       # SmoothL1Loss(reduction="none")
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Supervised loss computed only on samples with y_mask=1.

    Loss = rel_alpha * SmoothL1 + (1-rel_alpha) * relative absolute error.

    Returns
    -------
    loss: scalar tensor
    pred_clipped: pred after numeric clipping (still differentiable almost everywhere)
    """
    pred_clipped = torch.clamp(pred, min=clip_min, max=clip_max)

    loss_abs = smooth_l1(pred_clipped, y)  # (B,1)
    denom = torch.clamp(y, min=1.0)
    loss_rel = torch.abs(pred_clipped - y) / (denom + 1e-3)

    loss = rel_alpha * loss_abs + (1.0 - rel_alpha) * loss_rel
    loss = loss * y_mask

    denom_sup = torch.clamp(y_mask.sum(), min=1.0)
    return loss.sum() / denom_sup, pred_clipped


def cross_fault_consistency_loss(
    pred_full: torch.Tensor,    # (B,1)
    pred_masked: torch.Tensor,  # (B,1)
    same_masks: torch.Tensor,   # (B,1,H,W)
    *,
    smooth_l1: nn.Module,
) -> torch.Tensor:
    """
    Regression analogue of cross-fault consistency.

    The penalty is applied only when `same_masks` is not all-ones, indicating that
    fault barriers exist inside the patch.
    """
    has_fault = (same_masks.view(same_masks.size(0), -1).amin(dim=1) < 0.5)  # (B,)
    if not has_fault.any():
        return torch.zeros((), device=pred_full.device, dtype=pred_full.dtype)

    idx = torch.nonzero(has_fault, as_tuple=False).squeeze(1)
    return smooth_l1(pred_full[idx], pred_masked[idx]).mean()


def order_penalty_y_le_upper(
    pred: torch.Tensor,         # (B,1)
    upper: torch.Tensor,        # (B,1)
    upper_mask: torch.Tensor,   # (B,1)
) -> torch.Tensor:
    """
    Soft inequality penalty enforcing pred <= upper.

    L_ord = mean( relu(pred - upper)^2 ) over samples where upper_mask=1.
    """
    viol = F.relu(pred - upper)
    loss = (viol ** 2) * upper_mask
    denom = torch.clamp(upper_mask.sum(), min=1.0)
    return loss.sum() / denom


def compute_spatial_correlation_loss(
    pred: torch.Tensor,          # (B,1)
    masks: torch.Tensor,         # (B,1)
    rc: torch.Tensor,            # (B,2), [row, col]
    pixel_size_x: float,         # meter per col
    pixel_size_y: float,         # meter per row
    range_m: float,              # Gaussian decay length
    cutoff_m: float,             # max distance to consider
    min_pairs: int = 1,
    pair_allow: Optional[torch.Tensor] = None,   # (B,B), bool
) -> torch.Tensor:
    """
    Distance-decay spatial correlation regularization (single target).

    Among valid samples:
      w_ij = exp( - d_ij^2 / (2*range_m^2) ) if d_ij <= cutoff_m else 0
      loss = weighted mean SmoothL1( pred_i - pred_j, 0 )

    If pair_allow is provided, it gates sample pairs globally:
      w_ij = w_ij * pair_allow_ij
    """
    if pred.ndim != 2 or pred.size(1) != 1:
        raise ValueError(f"pred must be (B,1), got {tuple(pred.shape)}")
    if masks.shape != pred.shape:
        raise ValueError(f"masks must have same shape as pred, got {tuple(masks.shape)} vs {tuple(pred.shape)}")
    if rc.ndim != 2 or rc.size(1) != 2:
        raise ValueError(f"rc must be (B,2), got {tuple(rc.shape)}")
    if pair_allow is not None:
        b = pred.size(0)
        if pair_allow.ndim != 2 or pair_allow.size(0) != b or pair_allow.size(1) != b:
            raise ValueError(f"pair_allow must be (B,B), got {tuple(pair_allow.shape)} for B={b}")

    device = pred.device
    dtype = pred.dtype
    eps = torch.tensor(1e-6, device=device, dtype=dtype)

    valid = masks[:, 0] > 0.5
    if valid.sum() < 2:
        return torch.tensor(0.0, device=device, dtype=dtype)

    p = pred[valid, 0]   # (N,)
    rc_v = rc[valid]     # (N,2)

    rr = rc_v[:, 0]
    cc = rc_v[:, 1]

    dr_m = (rr[:, None] - rr[None, :]) * float(pixel_size_y)
    dc_m = (cc[:, None] - cc[None, :]) * float(pixel_size_x)
    dist = torch.sqrt(dr_m * dr_m + dc_m * dc_m + eps)  # (N,N)

    range_m = max(float(range_m), 1.0)
    cutoff_m = max(float(cutoff_m), 1.0)

    w = torch.exp(-0.5 * (dist / range_m) ** 2)
    w = w * (dist <= cutoff_m).to(dtype)

    if pair_allow is not None:
        idx = torch.where(valid)[0]
        pa = pair_allow.index_select(0, idx).index_select(1, idx).to(dtype)
        w = w * pa

    tri = torch.triu(torch.ones_like(w, dtype=torch.bool), diagonal=1)
    w = w * tri.to(dtype)

    n_pairs = int((w > 0).sum().item())
    if n_pairs < int(min_pairs):
        return torch.tensor(0.0, device=device, dtype=dtype)

    diff = p[:, None] - p[None, :]
    pair_loss = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none")

    return (w * pair_loss).sum() / (w.sum() + eps)