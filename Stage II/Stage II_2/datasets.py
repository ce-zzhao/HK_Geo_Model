# -*- coding: utf-8 -*-
"""
Datasets for patch-based regression of fill/colluvium interface depth.

Each sample returns:
- x: (C,H,W) normalized patch
- y: (1,) target depth in meters
- y_mask: (1,) 1 if y is valid
- same_mask: (1,H,W) connectivity mask that does not cross fault pixels
- upper_u: (1,) soil-rock depth at the borehole location (may be missing)
- upper_mask: (1,) 1 if upper_u is valid
- rc: (2,) [row, col], only when return_rc=True
"""

from __future__ import annotations

import random
from collections import deque
from typing import Deque, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class BoreholePatchDataset(Dataset):
    """Borehole-centered patch dataset for regression."""

    def __init__(
        self,
        df: pd.DataFrame,
        arr_all: np.ndarray,
        fault_mask: np.ndarray,
        soil_upper_grid: np.ndarray,
        patch: int,
        augment: bool,
        channel_mean: np.ndarray,
        channel_std: np.ndarray,
        return_rc: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.arr = arr_all
        self.fault_mask = fault_mask.astype(bool)
        self.soil_upper = soil_upper_grid.astype(np.float32)  # keep NaNs to indicate "unavailable"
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
        Flood-fill from the patch center without crossing faults (4-neighborhood).

        If the center pixel is on a fault, return an all-ones mask to avoid
        generating an empty or unstable masked input.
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

        y = float(row["y"])
        y_mask = float(row["y_mask"])

        upper = float(self.soil_upper[r, c])  # may be NaN
        upper_mask = 0.0 if np.isnan(upper) else 1.0
        if upper_mask < 0.5:
            upper = 0.0  # ignored by upper_mask

        x_t = torch.tensor(patch, dtype=torch.float32)
        y_t = torch.tensor([y], dtype=torch.float32)
        y_mask_t = torch.tensor([y_mask], dtype=torch.float32)
        same_t = torch.tensor(same_mask[np.newaxis, ...], dtype=torch.float32)
        upper_t = torch.tensor([upper], dtype=torch.float32)
        upper_mask_t = torch.tensor([upper_mask], dtype=torch.float32)

        if self.return_rc:
            rc_t = torch.tensor([float(r), float(c)], dtype=torch.float32)
            return x_t, y_t, y_mask_t, same_t, upper_t, upper_mask_t, rc_t

        return x_t, y_t, y_mask_t, same_t, upper_t, upper_mask_t