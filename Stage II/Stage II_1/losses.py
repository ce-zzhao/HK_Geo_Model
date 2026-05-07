# -*- coding: utf-8 -*-
"""
Loss functions for condition classification training.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def symmetric_kl_from_logits(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """
    Symmetric KL divergence between categorical distributions induced by two logits tensors.

    Both inputs are shaped (B, K). The output is a scalar tensor.
    """
    logp_a = F.log_softmax(logits_a, dim=1)
    logp_b = F.log_softmax(logits_b, dim=1)
    p_a = torch.softmax(logits_a, dim=1)
    p_b = torch.softmax(logits_b, dim=1)

    kl_ab = F.kl_div(logp_a, p_b, reduction="batchmean")
    kl_ba = F.kl_div(logp_b, p_a, reduction="batchmean")
    return 0.5 * (kl_ab + kl_ba)


def compute_cross_fault_consistency_loss(
    logits_full: torch.Tensor,     # (B, K)
    logits_masked: torch.Tensor,   # (B, K)
    same_masks: torch.Tensor,      # (B, 1, H, W)
) -> torch.Tensor:
    """
    Cross-fault consistency penalty.

    The penalty is applied only to samples whose `same_masks` is not all-ones,
    which indicates the patch is split by faults (i.e., masking removes some pixels).

    Returns a scalar loss. If no samples are eligible, the loss is 0.
    """
    if same_masks.ndim != 4:
        raise ValueError(f"same_masks must have shape (B,1,H,W); got {tuple(same_masks.shape)}")

    has_fault = (same_masks.view(same_masks.size(0), -1).amin(dim=1) < 0.5)  # (B,)
    if not has_fault.any():
        return torch.zeros((), device=logits_full.device, dtype=logits_full.dtype)

    idx = torch.nonzero(has_fault, as_tuple=False).squeeze(1)
    return symmetric_kl_from_logits(logits_full[idx], logits_masked[idx])


def compute_spatial_correlation_loss_classification(
    logits: torch.Tensor,            # (B,K)
    rc: torch.Tensor,                # (B,2), [row,col]
    pixel_size_x: float,             # meter per col
    pixel_size_y: float,             # meter per row
    range_m: float,                  # Gaussian decay length
    cutoff_m: float,                 # max pair distance considered
    min_pairs: int = 1,
    pair_allow: Optional[torch.Tensor] = None,  # (B,B), bool
) -> torch.Tensor:
    """
    Spatial smoothness on class distributions using weighted pairwise symmetric KL.

    For i<j:
      w_ij = exp( -d_ij^2 / (2*range_m^2) ) if d_ij <= cutoff_m else 0
      L_ij = SymKL( softmax(logits_i), softmax(logits_j) )

    loss = weighted mean of L_ij over allowed pairs.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be (B,K), got {tuple(logits.shape)}")
    if rc.ndim != 2 or rc.size(1) != 2:
        raise ValueError(f"rc must be (B,2), got {tuple(rc.shape)}")
    if pair_allow is not None:
        b = logits.size(0)
        if pair_allow.ndim != 2 or pair_allow.size(0) != b or pair_allow.size(1) != b:
            raise ValueError(f"pair_allow must be (B,B), got {tuple(pair_allow.shape)} for B={b}")

    bsz = logits.size(0)
    if bsz < 2:
        return torch.zeros((), device=logits.device, dtype=logits.dtype)

    eps = torch.tensor(1e-6, device=logits.device, dtype=logits.dtype)

    rr = rc[:, 0]
    cc = rc[:, 1]
    dr_m = (rr[:, None] - rr[None, :]) * float(pixel_size_y)
    dc_m = (cc[:, None] - cc[None, :]) * float(pixel_size_x)
    dist = torch.sqrt(dr_m * dr_m + dc_m * dc_m + eps)

    range_m = max(float(range_m), 1.0)
    cutoff_m = max(float(cutoff_m), 1.0)

    w = torch.exp(-0.5 * (dist / range_m) ** 2)
    w = w * (dist <= cutoff_m).to(logits.dtype)

    if pair_allow is not None:
        w = w * pair_allow.to(logits.dtype)

    tri = torch.triu(torch.ones_like(w, dtype=torch.bool), diagonal=1)
    w = w * tri.to(logits.dtype)

    n_pairs = int((w > 0).sum().item())
    if n_pairs < int(min_pairs):
        return torch.zeros((), device=logits.device, dtype=logits.dtype)

    logp = F.log_softmax(logits, dim=1)  # (B,K)
    p = torch.softmax(logits, dim=1)     # (B,K)

    # KL(i||j) = sum_k p_i(k) * (logp_i(k) - logp_j(k))
    kl_ij = (p[:, None, :] * (logp[:, None, :] - logp[None, :, :])).sum(dim=-1)  # (B,B)
    sym_kl = 0.5 * (kl_ij + kl_ij.transpose(0, 1))  # (B,B), >=0

    return (w * sym_kl).sum() / (w.sum() + eps)