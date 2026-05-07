# -*- coding: utf-8 -*-
"""
PyTorch datasets used for training.

- BoreholeDataset: borehole-centered patches with optional data augmentation and
  a connectivity mask to enforce cross-fault consistency.
- BoundaryConstraintDataset: boundary patches used for an offshore
  nearest-neighbor soft constraint.
"""

from __future__ import annotations

import random
from collections import deque
from typing import Deque, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class BoreholeDataset(Dataset):
    """
    Borehole-centered patch dataset.

    Returns
    -------
    x : torch.FloatTensor
        Shape (C, H, W).
    y : torch.FloatTensor
        Shape (2,), targets [soil-rock, weathered-bedrock] in meters.
    masks : torch.FloatTensor
        Shape (2,), 1 if the corresponding label is valid, else 0.
    same_side_mask : torch.FloatTensor
        Shape (1, H, W), connectivity mask obtained by flood-fill from patch center
        without crossing fault pixels (4-neighborhood).
    rc : torch.FloatTensor, optional
        Shape (2,), center pixel indices [row, col].
        Returned only when return_rc=True.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        arr_all: np.ndarray,
        fault_mask: np.ndarray,
        patch: int,
        augment: bool,
        channel_mean: np.ndarray,
        channel_std: np.ndarray,
        return_rc: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.arr = arr_all
        self.fault_mask = fault_mask.astype(bool)
        self.rad = patch // 2
        self.augment = augment
        self.mean = channel_mean
        self.std = channel_std
        self.return_rc = return_rc

    def __len__(self) -> int:
        return len(self.df)

    @staticmethod
    def _same_side_mask(fault_patch: np.ndarray) -> np.ndarray:
        """
        Flood-fill mask from patch center without crossing fault pixels.

        If the center pixel is a fault, the mask is set to ones to avoid producing
        an empty/degenerate input when fault-masking is applied.
        """
        h, w = fault_patch.shape
        cr, cc = h // 2, w // 2

        if fault_patch[cr, cc]:
            return np.ones((h, w), dtype=np.float32)

        visited = np.zeros((h, w), dtype=bool)
        dq: Deque[Tuple[int, int]] = deque([(cr, cc)])
        visited[cr, cc] = True

        while dq:
            r, c = dq.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w:
                    if (not visited[nr, nc]) and (not fault_patch[nr, nc]):
                        visited[nr, nc] = True
                        dq.append((nr, nc))

        return visited.astype(np.float32)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        r, c = int(row["r"]), int(row["c"])

        patch = self.arr[:, r - self.rad : r + self.rad + 1, c - self.rad : c + self.rad + 1].copy()
        for i in range(patch.shape[0]):
            patch[i] = (patch[i] - self.mean[i]) / self.std[i]

        fault_patch = self.fault_mask[r - self.rad : r + self.rad + 1, c - self.rad : c + self.rad + 1]
        same_mask = self._same_side_mask(fault_patch)

        if self.augment:
            if random.random() < 0.5:
                patch = np.flip(patch, axis=1).copy()
                same_mask = np.flip(same_mask, axis=0).copy()
            if random.random() < 0.5:
                patch = np.flip(patch, axis=2).copy()
                same_mask = np.flip(same_mask, axis=1).copy()
            k = random.randint(0, 3)
            if k:
                patch = np.rot90(patch, k, axes=(1, 2)).copy()
                same_mask = np.rot90(same_mask, k, axes=(0, 1)).copy()

        x_t = torch.tensor(patch, dtype=torch.float32)
        y_t = torch.tensor([float(row["y1"]), float(row["y2"])], dtype=torch.float32)
        m_t = torch.tensor([float(row["mask1"]), float(row["mask2"])], dtype=torch.float32)
        same_t = torch.tensor(same_mask[np.newaxis, ...], dtype=torch.float32)

        if self.return_rc:
            rc_t = torch.tensor([float(r), float(c)], dtype=torch.float32)
            return x_t, y_t, m_t, same_t, rc_t

        return x_t, y_t, m_t, same_t


class BoundaryConstraintDataset(Dataset):
    """
    Patch dataset for boundary soft constraints (soil-rock depth only).
    """

    def __init__(
        self,
        rows: np.ndarray,
        cols: np.ndarray,
        targets: np.ndarray,
        quality: np.ndarray,
        arr_all: np.ndarray,
        patch: int,
        channel_mean: np.ndarray,
        channel_std: np.ndarray,
    ):
        self.rows = rows
        self.cols = cols
        self.targets = targets
        self.quality = quality
        self.arr = arr_all
        self.rad = patch // 2
        self.mean = channel_mean
        self.std = channel_std

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = int(self.rows[idx])
        c = int(self.cols[idx])

        patch = self.arr[:, r - self.rad : r + self.rad + 1, c - self.rad : c + self.rad + 1].copy()
        for i in range(patch.shape[0]):
            patch[i] = (patch[i] - self.mean[i]) / self.std[i]

        return (
            torch.tensor(patch, dtype=torch.float32),
            torch.tensor(self.targets[idx], dtype=torch.float32),
            torch.tensor(self.quality[idx], dtype=torch.float32),
        )