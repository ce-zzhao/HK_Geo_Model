# -*- coding: utf-8 -*-
"""
Post-processing utilities.

This module provides stratigraphic condition-based masking:
set predicted fill/colluvium depth to NoData where an stratigraphic condition raster
equals any specified class values (e.g., condition 1 or 2).
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject


def mask_raster_by_condition(
    *,
    fill_path: str,
    condition_path: str,
    out_path: str,
    mask_values: Tuple[int, ...] = (1, 2),
    resampling: Resampling = Resampling.nearest,
    dst_nodata: Optional[float] = None,
) -> None:
    """
    Set pixels in `fill_path` to NoData where `condition_path` equals any of `mask_values`.

    Implementation details
    ----------------------
    - The condition raster is aligned to the fill raster grid if needed (nearest neighbor).
    - The output NoData is taken from the fill raster if present; otherwise defaults to -9999,
      unless `dst_nodata` is explicitly provided.
    """
    with rasterio.open(fill_path) as fill_ds:
        fill = fill_ds.read(1).astype(np.float32)
        meta = fill_ds.meta.copy()
        fill_nodata = fill_ds.nodata
        ref_shape = (fill_ds.height, fill_ds.width)
        ref_transform = fill_ds.transform
        ref_crs = fill_ds.crs

    out_nodata = float(dst_nodata) if dst_nodata is not None else (float(fill_nodata) if fill_nodata is not None else -9999.0)

    with rasterio.open(condition_path) as cond_ds:
        cond_src = cond_ds.read(1)
        cond_nodata = cond_ds.nodata

        aligned = np.full(ref_shape, cond_nodata if cond_nodata is not None else 0, dtype=cond_src.dtype)

        if (
            (cond_ds.height, cond_ds.width) == ref_shape
            and cond_ds.transform == ref_transform
            and cond_ds.crs == ref_crs
        ):
            aligned = cond_src
        else:
            reproject(
                source=cond_src,
                destination=aligned,
                src_transform=cond_ds.transform,
                src_crs=cond_ds.crs,
                dst_transform=ref_transform,
                dst_crs=ref_crs,
                resampling=resampling,
                dst_nodata=cond_nodata if cond_nodata is not None else 0,
            )

    cond_mask = np.isin(aligned, np.asarray(mask_values, dtype=aligned.dtype))
    if cond_nodata is not None:
        cond_mask &= (aligned != cond_nodata)

    # Normalize NaNs to NoData for a clean final product
    nan_mask = np.isnan(fill)
    if np.any(nan_mask):
        fill[nan_mask] = out_nodata

    fill[cond_mask] = out_nodata

    meta.update(dtype="float32", nodata=out_nodata, compress="LZW", count=1)
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(fill.astype(np.float32), 1)