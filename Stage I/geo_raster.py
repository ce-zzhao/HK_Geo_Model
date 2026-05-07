# -*- coding: utf-8 -*-
"""
Geospatial raster/vector utilities.

This module contains I/O, reprojection/resampling, rasterization, masking, and
a minimal binary erosion used to create a land-side boundary ring.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.mask import mask as rio_mask
from rasterio.warp import reproject


def replace_nodata_with_nan(arr: np.ndarray, ds: rasterio.io.DatasetReader) -> np.ndarray:
    """Replace explicit nodata values with NaN if nodata is defined."""
    nodata = ds.nodata
    if nodata is None:
        return arr
    return np.where(arr == nodata, np.nan, arr)


def apply_mask_nan(arr: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    """
    Apply a boolean mask and set outside pixels to NaN.

    Parameters
    ----------
    arr : np.ndarray
        Either (H, W) or (C, H, W).
    mask_bool : np.ndarray
        Boolean AOI mask of shape (H, W).

    Returns
    -------
    np.ndarray
        Masked array with NaNs outside the AOI.
    """
    if arr.ndim == 2:
        return np.where(mask_bool, arr, np.nan)
    if arr.ndim == 3:
        out = arr.copy()
        out[:, ~mask_bool] = np.nan
        return out
    raise ValueError("Unsupported array dimensionality; expected 2D or 3D array.")


def read_and_resample_multiband(
    src_path: str,
    ref_shape: Tuple[int, int],
    ref_transform,
    ref_crs,
    resampling: Resampling = Resampling.bilinear,
) -> np.ndarray:
    """Read a multi-band raster and reproject/resample it to a reference grid."""
    with rasterio.open(src_path) as src:
        dst = np.full((src.count, ref_shape[0], ref_shape[1]), np.nan, dtype=np.float32)
        for band in range(1, src.count + 1):
            reproject(
                source=rasterio.band(src, band),
                destination=dst[band - 1],
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=ref_transform,
                dst_crs=ref_crs,
                dst_nodata=np.nan,
                resampling=resampling,
            )
    return dst


def read_and_resample_singleband(
    src_path: str,
    ref_shape: Tuple[int, int],
    ref_transform,
    ref_crs,
    resampling: Resampling = Resampling.bilinear,
) -> np.ndarray:
    """Read a single-band raster and reproject/resample it to a reference grid."""
    with rasterio.open(src_path) as src:
        dst = np.full(ref_shape, np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=ref_transform,
            dst_crs=ref_crs,
            dst_nodata=np.nan,
            resampling=resampling,
        )
    return dst


def binary_erosion_numpy(mask_bool: np.ndarray, iterations: int = 1) -> np.ndarray:
    """
    Binary erosion with an 8-neighborhood implemented in NumPy.

    This avoids adding an external dependency (e.g., SciPy morphology) and is
    used to create a narrow boundary ring on the land side of the AOI.
    """
    def erode_once(m: np.ndarray) -> np.ndarray:
        h, w = m.shape
        out = m.copy()

        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue

                shifted = np.zeros_like(m, dtype=bool)

                src_r0 = max(0, -dr)
                src_r1 = h - max(0, dr)
                src_c0 = max(0, -dc)
                src_c1 = w - max(0, dc)

                dst_r0 = max(0, dr)
                dst_r1 = h - max(0, -dr)
                dst_c0 = max(0, dc)
                dst_c1 = w - max(0, -dc)

                if src_r0 >= src_r1 or src_c0 >= src_c1:
                    return np.zeros_like(m, dtype=bool)

                shifted[dst_r0:dst_r1, dst_c0:dst_c1] = m[src_r0:src_r1, src_c0:src_c1]
                out &= shifted

                if not out.any():
                    return out

        return out

    result = mask_bool.copy()
    for _ in range(iterations):
        result = erode_once(result)
        if not result.any():
            break
    return result


def rasterize_geology_onehot(
    geology_path: str,
    field: str,
    out_shape: Tuple[int, int],
    transform,
    crs,
    mask_aoi: Optional[np.ndarray] = None,
    unknown_name: str = "__unknown__",
    all_touched: bool = False,
    dtype=np.float32,
) -> Tuple[np.ndarray, List[str], Dict[str, int]]:
    """
    Rasterize a polygon geology layer into one-hot channels based on an attribute field.

    Notes
    -----
    - Each unique category becomes a channel (0/1).
    - Missing/empty categories are mapped to `unknown_name`.
    - Pixels inside the AOI not covered by any polygon are assigned to `unknown_name`.

    Returns
    -------
    arr_geo : (C, H, W) float32
    classes : list[str]
    class_to_idx : dict[str, int]
    """
    gdf = gpd.read_file(geology_path)
    if gdf.empty:
        raise ValueError(f"Geology layer is empty: {geology_path}")

    gdf = gdf.to_crs(crs)
    if field not in gdf.columns:
        raise ValueError(f"Field '{field}' not found. Available fields: {list(gdf.columns)}")

    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notnull()].copy()

    vals = gdf[field].astype("string").fillna(unknown_name)
    vals = vals.replace({"<NA>": unknown_name}).str.strip().replace({"": unknown_name})
    gdf["_cls_"] = vals

    classes = sorted(gdf["_cls_"].unique().tolist())
    if unknown_name not in classes:
        classes.append(unknown_name)

    class_to_idx = {c: i for i, c in enumerate(classes)}
    h, w = out_shape
    arr = np.zeros((len(classes), h, w), dtype=dtype)

    for cls in classes:
        if cls == unknown_name:
            continue
        sub = gdf[gdf["_cls_"] == cls]
        if sub.empty:
            continue
        shapes = [(geom, 1) for geom in sub.geometry]
        band = rasterize(
            shapes,
            out_shape=(h, w),
            transform=transform,
            fill=0,
            dtype=np.uint8,
            all_touched=all_touched,
        ).astype(dtype)
        arr[class_to_idx[cls]] = band

    known_sum = arr.sum(axis=0)
    unknown = (known_sum < 0.5).astype(dtype)

    if mask_aoi is not None:
        unknown *= mask_aoi.astype(dtype)
        arr[:, ~mask_aoi] = 0.0

    arr[class_to_idx[unknown_name]] = unknown
    return arr.astype(np.float32), classes, class_to_idx


def clip_raster_to_aoi(src_path: str, out_path: str, aoi_gdf: gpd.GeoDataFrame) -> None:
    """Clip a raster to the AOI polygon and save the cropped raster."""
    with rasterio.open(src_path) as src:
        out_img, out_transform = rio_mask(src, aoi_gdf.geometry, crop=True)
        out_meta = src.meta.copy()
        out_meta.update(
            dtype="float32",
            height=out_img.shape[1],
            width=out_img.shape[2],
            transform=out_transform,
        )
        with rasterio.open(out_path, "w", **out_meta) as dst:
            dst.write(out_img)