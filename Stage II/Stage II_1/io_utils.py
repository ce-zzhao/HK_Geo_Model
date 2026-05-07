# -*- coding: utf-8 -*-
"""
I/O helpers for exporting full-grid predictions.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import rasterio
import torch


@torch.no_grad()
def predict_full_grid(
    model: torch.nn.Module,
    arr_all: np.ndarray,               # (C, H, W)
    channel_mean: np.ndarray,          # (C,)
    channel_std: np.ndarray,           # (C,)
    *,
    device: torch.device,
    patch: int,
    mask_aoi: np.ndarray,              # (H, W) bool
    class_values: Tuple[int, ...],
) -> Dict[str, np.ndarray]:
    """
    Run sliding-window prediction over the full grid.

    Returns
    -------
    dict with:
      - class: (H, W) uint8, 0 is nodata
      - logits: (K, H, W) float32, NaN outside valid region
    """
    model.eval()
    n_classes = len(class_values)
    idx_to_value = {i: int(v) for i, v in enumerate(class_values)}

    nrows, ncols = arr_all.shape[1], arr_all.shape[2]
    rad = patch // 2

    arr_pred_class = np.zeros((nrows, ncols), dtype=np.uint8)
    arr_pred_logits = np.full((n_classes, nrows, ncols), np.nan, dtype=np.float32)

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
        logits = model(batch).cpu().numpy()
        preds = np.argmax(logits, axis=1)

        for j, c in enumerate(cols):
            arr_pred_class[r, c] = idx_to_value[int(preds[j])]
            arr_pred_logits[:, r, c] = logits[j].astype(np.float32)

    # Enforce nodata outside the valid prediction region and outside AOI.
    arr_pred_class[:rad, :] = 0
    arr_pred_class[-rad:, :] = 0
    arr_pred_class[:, :rad] = 0
    arr_pred_class[:, -rad:] = 0
    arr_pred_class[~mask_aoi] = 0

    arr_pred_logits[:, :rad, :] = np.nan
    arr_pred_logits[:, -rad:, :] = np.nan
    arr_pred_logits[:, :, :rad] = np.nan
    arr_pred_logits[:, :, -rad:] = np.nan
    arr_pred_logits[:, ~mask_aoi] = np.nan

    return {"class": arr_pred_class, "logits": arr_pred_logits}


def write_class_and_logits_geotiff(
    *,
    ref_ds: rasterio.io.DatasetReader,
    out_class_path: str,
    out_logits_path: str,
    class_arr: np.ndarray,     # (H, W) uint8
    logits_arr: np.ndarray,    # (K, H, W) float32
) -> None:
    """Write class raster and logits raster using metadata from a reference dataset."""
    meta_class = ref_ds.meta.copy()
    meta_class.update(count=1, dtype="uint8", nodata=0, compress="LZW")
    with rasterio.open(out_class_path, "w", **meta_class) as dst:
        dst.write(class_arr, 1)

    meta_logits = ref_ds.meta.copy()
    meta_logits.update(count=logits_arr.shape[0], dtype="float32", nodata=np.nan, compress="LZW")
    with rasterio.open(out_logits_path, "w", **meta_logits) as dst:
        dst.write(logits_arr)