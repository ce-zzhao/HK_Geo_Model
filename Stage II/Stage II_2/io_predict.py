# -*- coding: utf-8 -*-
"""
Full-grid inference and raster export utilities.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import rasterio
import torch


@torch.no_grad()
def predict_full_grid_regression(
    model: torch.nn.Module,
    *,
    arr_all: np.ndarray,        # (C,H,W)
    channel_mean: np.ndarray,   # (C,)
    channel_std: np.ndarray,    # (C,)
    device: torch.device,
    patch: int,
    clip_min: float,
    clip_max: float,
    mask_aoi: np.ndarray,       # (H,W) bool
) -> np.ndarray:
    """
    Sliding-window prediction over the full grid.

    Returns
    -------
    arr_pred: (H,W) float32 with NaN outside AOI and outside valid patch borders.
    """
    model.eval()
    nrows, ncols = arr_all.shape[1], arr_all.shape[2]
    rad = patch // 2

    arr_pred = np.full((nrows, ncols), np.nan, dtype=np.float32)

    for r in range(rad, nrows - rad):
        patches = []
        cols = list(range(rad, ncols - rad))

        for c in cols:
            img = arr_all[:, r - rad : r + rad + 1, c - rad : c + rad + 1].copy()
            for i in range(img.shape[0]):
                img[i] = (img[i] - channel_mean[i]) / channel_std[i]
            patches.append(img)

        if not patches:
            continue

        batch = torch.tensor(np.asarray(patches), dtype=torch.float32, device=device)
        out = model(batch).detach().cpu().numpy()[:, 0]
        out = np.clip(out, clip_min, clip_max).astype(np.float32)

        arr_pred[r, rad : ncols - rad] = out

    # Force NaN outside AOI and borders
    arr_pred[:rad, :] = np.nan
    arr_pred[-rad:, :] = np.nan
    arr_pred[:, :rad] = np.nan
    arr_pred[:, -rad:] = np.nan
    arr_pred[~mask_aoi] = np.nan

    return arr_pred


def write_singleband_float_geotiff(
    *,
    ref_ds: rasterio.io.DatasetReader,
    out_path: str,
    arr: np.ndarray,            # (H,W)
    nodata: float | None = None,
) -> None:
    """Write a single-band float32 GeoTIFF using metadata from a reference dataset."""
    meta = ref_ds.meta.copy()
    meta.update(count=1, dtype="float32", compress="LZW")
    if nodata is not None:
        meta.update(nodata=float(nodata))

    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(arr.astype(np.float32), 1)