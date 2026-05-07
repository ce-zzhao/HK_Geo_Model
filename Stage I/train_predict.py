# -*- coding: utf-8 -*-
"""
Stratigraphic interface depth modeling workflow (Hong Kong case study).

This script is the main executable entry point:
1) Build reference grid from IDW prior rasters
2) Prepare input channels: IDW priors, geology one-hot, DEM, coordinate channels, fault mask
3) Prepare borehole patch dataset and optional offshore boundary constraints
4) Train UNet regressor with supervised + cross-fault + boundary + spatial-correlation losses
5) Export full-grid predictions as GeoTIFF and save model weights/metadata

All paths are read from paths.py and must be edited before running.
"""

from __future__ import annotations

import copy
import os
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import rowcol
from scipy import ndimage
from scipy.spatial import cKDTree

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from config import Config
from paths import PATHS
from seed import set_global_seed
from geo_raster import (
    apply_mask_nan,
    binary_erosion_numpy,
    clip_raster_to_aoi,
    read_and_resample_multiband,
    read_and_resample_singleband,
    rasterize_geology_onehot,
    replace_nodata_with_nan,
)
from datasets import BoreholeDataset, BoundaryConstraintDataset
from model import UNetRegressor
from losses import (
    compute_boundary_loss,
    compute_cross_fault_consistency_loss,
    compute_spatial_correlation_loss,
    compute_supervised_loss,
)
from evals import evaluate_boreholes, evaluate_boundary_constraint
from plotting import scatter_plot


CFG = Config()


def _prepare_boundary_constraint(
    *,
    ref_transform,
    ref_crs,
    nrows: int,
    ncols: int,
    mask_aoi: np.ndarray,
    patch: int,
    seabed_path: str,
    quatbase_path: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare boundary soft constraint samples using an offshore nearest-neighbor rule.

    Returns empty arrays if no valid offshore data exist or no samples pass the
    distance/patch constraints.
    """
    seabed = read_and_resample_singleband(seabed_path, (nrows, ncols), ref_transform, ref_crs)
    quatbase = read_and_resample_singleband(quatbase_path, (nrows, ncols), ref_transform, ref_crs)

    quat_depth = np.abs(seabed - quatbase).astype(np.float32)
    quat_depth = np.where(np.isfinite(quat_depth), quat_depth, np.nan)

    mask_quat = np.isfinite(quat_depth) & (~mask_aoi)
    quat_depth = np.where(mask_quat, quat_depth, np.nan)

    pixel_size_x = abs(ref_transform.a)
    pixel_size_y = abs(ref_transform.e)
    pixel_size_mean = (pixel_size_x + pixel_size_y) / 2.0

    boundary_direct_threshold = max(CFG.boundary_direct_threshold_m, 2.0 * pixel_size_mean)
    search_radius_m = max(pixel_size_mean, CFG.boundary_max_search_px * pixel_size_mean)

    print(
        f"Quatbase valid offshore pixels: {int(mask_quat.sum())} | "
        f"pixel size ≈ {pixel_size_mean:.2f} m | "
        f"NN acceptance threshold: {boundary_direct_threshold:.2f} m | "
        f"NN search radius: {search_radius_m:.2f} m"
    )

    boundary_inner = binary_erosion_numpy(mask_aoi, iterations=CFG.boundary_ring_width)
    mask_boundary = (mask_aoi & (~boundary_inner)) if boundary_inner.any() else mask_aoi.copy()
    print(f"Land-side boundary pixels: {int(mask_boundary.sum())}")

    if mask_quat.sum() == 0:
        print("Warning: no valid offshore Quatbase values; boundary soft constraint disabled.")
        return (
            np.array([], dtype=np.int32),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
        )

    valid_rows, valid_cols = np.where(mask_quat)
    valid_x, valid_y = rasterio.transform.xy(ref_transform, valid_rows, valid_cols, offset="center")
    valid_points = np.column_stack([np.asarray(valid_x, np.float64), np.asarray(valid_y, np.float64)])
    valid_values = quat_depth[valid_rows, valid_cols].astype(np.float32)

    tree = cKDTree(valid_points)

    rad = patch // 2
    br_all, bc_all = np.where(mask_boundary)
    inside = (
        (br_all >= rad) & (br_all < nrows - rad) &
        (bc_all >= rad) & (bc_all < ncols - rad)
    )
    br_all = br_all[inside]
    bc_all = bc_all[inside]

    if br_all.size == 0:
        print("Warning: no boundary pixels remain after patch-size constraints.")
        return (
            np.array([], dtype=np.int32),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            np.array([], dtype=np.float32),
        )

    bx, by = rasterio.transform.xy(ref_transform, br_all, bc_all, offset="center")
    b_points = np.column_stack([np.asarray(bx, np.float64), np.asarray(by, np.float64)])

    distances, indices = tree.query(b_points, k=1, distance_upper_bound=search_radius_m, workers=-1)

    rows_list: List[int] = []
    cols_list: List[int] = []
    targets_list: List[float] = []
    quality_list: List[float] = []

    accepted = skipped_far = skipped_invalid = 0

    for i in range(b_points.shape[0]):
        d = float(distances[i])
        idx = int(indices[i])

        if (not np.isfinite(d)) or (idx >= valid_points.shape[0]):
            skipped_far += 1
            continue

        if d > boundary_direct_threshold:
            skipped_far += 1
            continue

        cand = float(valid_values[idx])
        if (not np.isfinite(cand)) or cand <= 0:
            skipped_invalid += 1
            continue

        rows_list.append(int(br_all[i]))
        cols_list.append(int(bc_all[i]))
        targets_list.append(float(np.clip(cand, CFG.clip_min, CFG.clip_max)))
        quality_list.append(1.0)

        accepted += 1

    rows = np.asarray(rows_list, dtype=np.int32)
    cols = np.asarray(cols_list, dtype=np.int32)
    targets = np.asarray(targets_list, dtype=np.float32)
    quality = np.asarray(quality_list, dtype=np.float32)

    if rows.size > 0:
        print(
            f"Boundary constraint samples (NN-only): {rows.size} "
            f"(accepted={accepted}, skipped_far={skipped_far}, skipped_invalid={skipped_invalid})"
        )
    else:
        print("Warning: no valid boundary constraint samples; boundary loss disabled.")

    return rows, cols, targets, quality


def _line_crosses_fault(
    r0: int,
    c0: int,
    r1: int,
    c1: int,
    fault_block_mask: np.ndarray,
) -> bool:
    """
    Check whether the rasterized line segment between two pixels intersects fault mask.

    Uses DDA-style discretization with rounding on a regular grid.
    """
    steps = int(max(abs(r1 - r0), abs(c1 - c0)))
    if steps == 0:
        return bool(fault_block_mask[r0, c0])

    rr = np.rint(np.linspace(r0, r1, steps + 1)).astype(np.int32)
    cc = np.rint(np.linspace(c0, c1, steps + 1)).astype(np.int32)

    rr = np.clip(rr, 0, fault_block_mask.shape[0] - 1)
    cc = np.clip(cc, 0, fault_block_mask.shape[1] - 1)

    return bool(fault_block_mask[rr, cc].any())


def _build_pair_allow_mask(
    rc_batch: np.ndarray,             # (B,2) [row,col]
    fault_block_mask: np.ndarray,     # (H,W) bool
    pixel_size_x: float,
    pixel_size_y: float,
    cutoff_m: float,
) -> np.ndarray:
    """
    Build pair gate mask for spatial loss.

    True  -> pair can contribute
    False -> pair is blocked because line crosses fault

    For pairs farther than cutoff_m, keep True (they will be zero-weighted anyway
    by distance cutoff in spatial loss, so no need to do crossing test).
    """
    bsz = rc_batch.shape[0]
    out = np.ones((bsz, bsz), dtype=bool)

    for i in range(bsz):
        r0, c0 = int(rc_batch[i, 0]), int(rc_batch[i, 1])

        for j in range(i + 1, bsz):
            r1, c1 = int(rc_batch[j, 0]), int(rc_batch[j, 1])

            dr_m = abs(r1 - r0) * float(pixel_size_y)
            dc_m = abs(c1 - c0) * float(pixel_size_x)
            dij_m = float(np.hypot(dr_m, dc_m))

            # Distance cutoff already zeroes this pair in loss, skip expensive crossing test
            if dij_m > float(cutoff_m):
                continue

            allow = not _line_crosses_fault(r0, c0, r1, c1, fault_block_mask)
            out[i, j] = allow
            out[j, i] = allow

    np.fill_diagonal(out, True)
    return out


def main() -> None:
    set_global_seed(CFG.seed)

    os.makedirs(PATHS["out_dir"], exist_ok=True)
    os.makedirs(PATHS["save_dir"], exist_ok=True)

    out_raw_y1 = os.path.join(PATHS["out_dir"], "soil_rock_depth_cnn_raw.tif")
    out_raw_y2 = os.path.join(PATHS["out_dir"], "weather_bedrock_depth_cnn_raw.tif")
    out_final_y1 = os.path.join(PATHS["out_dir"], "soil_rock_depth_cnn_aoi.tif")
    out_final_y2 = os.path.join(PATHS["out_dir"], "weather_bedrock_depth_cnn_aoi.tif")

    # ---------------------------------------------------------------------
    # 1) Reference grid from IDW prior rasters
    # ---------------------------------------------------------------------
    ds_soil = rasterio.open(PATHS["idw_soil"])
    ds_weather = rasterio.open(PATHS["idw_weather"])

    if (ds_soil.width != ds_weather.width) or (ds_soil.height != ds_weather.height):
        raise ValueError("IDW rasters have different dimensions.")
    if ds_soil.transform != ds_weather.transform:
        raise ValueError("IDW rasters have different geotransforms.")

    nrows, ncols = ds_soil.height, ds_soil.width
    ref_transform = ds_soil.transform
    ref_crs = ds_soil.crs
    pixel_size_x = abs(ref_transform.a)
    pixel_size_y = abs(ref_transform.e)

    print(f"Reference grid: {nrows} x {ncols}")
    print(
        f"Spatial correlation settings: "
        f"lambda={CFG.spatial_lambda}, range={CFG.spatial_range_m} m, cutoff={CFG.spatial_cutoff_m} m"
    )

    arr_soil = replace_nodata_with_nan(ds_soil.read(1).astype(np.float32), ds_soil)
    arr_weather = replace_nodata_with_nan(ds_weather.read(1).astype(np.float32), ds_weather)

    # ---------------------------------------------------------------------
    # 2) DEM resampled to reference grid
    # ---------------------------------------------------------------------
    arr_dem = read_and_resample_multiband(
        PATHS["dem"], (nrows, ncols), ref_transform, ref_crs, resampling=Resampling.bilinear
    )
    if arr_dem.shape[0] != 1:
        print(f"Warning: DEM has {arr_dem.shape[0]} bands; expected 1 band.")

    # ---------------------------------------------------------------------
    # 3) AOI mask
    # ---------------------------------------------------------------------
    aoi = gpd.read_file(PATHS["aoi_shp"]).to_crs(ref_crs)
    mask_aoi = rasterize(
        [(geom, 1) for geom in aoi.geometry],
        out_shape=(nrows, ncols),
        transform=ref_transform,
        fill=0,
        dtype=np.uint8,
    ).astype(bool)

    # Apply AOI mask and convert NaNs to zeros for CNN inputs
    arr_soil = np.nan_to_num(apply_mask_nan(arr_soil, mask_aoi), nan=0.0, posinf=0.0, neginf=0.0)
    arr_weather = np.nan_to_num(apply_mask_nan(arr_weather, mask_aoi), nan=0.0, posinf=0.0, neginf=0.0)
    arr_dem = np.nan_to_num(apply_mask_nan(arr_dem, mask_aoi), nan=0.0, posinf=0.0, neginf=0.0)

    # ---------------------------------------------------------------------
    # 4) Geology one-hot rasterization
    # ---------------------------------------------------------------------
    arr_geo, geo_classes, _ = rasterize_geology_onehot(
        PATHS["geology_shp"],
        field=CFG.geology_field,
        out_shape=(nrows, ncols),
        transform=ref_transform,
        crs=ref_crs,
        mask_aoi=mask_aoi,
        unknown_name=CFG.geology_unknown_name,
        all_touched=False,
    )
    print(f"Geology classes (including unknown): {arr_geo.shape[0]}")

    # ---------------------------------------------------------------------
    # 5) Normalized row/column coordinates in [-1, 1]
    # ---------------------------------------------------------------------
    arr_row = np.tile(np.arange(nrows, dtype=np.float32).reshape(-1, 1), (1, ncols))
    arr_col = np.tile(np.arange(ncols, dtype=np.float32), (nrows, 1))
    arr_row = 2.0 * (arr_row / max(nrows - 1, 1)) - 1.0
    arr_col = 2.0 * (arr_col / max(ncols - 1, 1)) - 1.0

    # ---------------------------------------------------------------------
    # 6) Fault raster mask
    # ---------------------------------------------------------------------
    faults = gpd.read_file(PATHS["faults_shp"]).to_crs(ref_crs)
    fault_mask = rasterize(
        [(geom, 1) for geom in faults.geometry],
        out_shape=(nrows, ncols),
        transform=ref_transform,
        fill=0,
        dtype=np.uint8,
    ).astype(bool)
    fault_mask &= mask_aoi
    fault_mask_float = fault_mask.astype(np.float32)

    if CFG.fault_block_buffer_px > 0:
        k = 2 * CFG.fault_block_buffer_px + 1
        structure = np.ones((k, k), dtype=bool)
        fault_block_mask = ndimage.binary_dilation(fault_mask, structure=structure)
    else:
        fault_block_mask = fault_mask.copy()

    print(
        f"Fault pixels: raw={int(fault_mask.sum())}, "
        f"blocked(after dilation)={int(fault_block_mask.sum())}, "
        f"buffer_px={CFG.fault_block_buffer_px}"
    )

    # ---------------------------------------------------------------------
    # 7) Stack all input channels
    # ---------------------------------------------------------------------
    arr_all = np.concatenate(
        [
            arr_soil[np.newaxis, ...],
            arr_weather[np.newaxis, ...],
            arr_geo,
            arr_dem,
            arr_row[np.newaxis, ...],
            arr_col[np.newaxis, ...],
            fault_mask_float[np.newaxis, ...],
        ],
        axis=0,
    ).astype(np.float32)

    channel_mean = arr_all.reshape(arr_all.shape[0], -1).mean(axis=1)
    channel_std = arr_all.reshape(arr_all.shape[0], -1).std(axis=1) + 1e-6
    print(f"Total input channels: {arr_all.shape[0]}")

    # ---------------------------------------------------------------------
    # 8) Optional boundary soft constraint samples
    # ---------------------------------------------------------------------
    boundary_rows, boundary_cols, boundary_targets, boundary_quality = _prepare_boundary_constraint(
        ref_transform=ref_transform,
        ref_crs=ref_crs,
        nrows=nrows,
        ncols=ncols,
        mask_aoi=mask_aoi,
        patch=CFG.patch,
        seabed_path=PATHS["seabed"],
        quatbase_path=PATHS["quatbase"],
    )

    # ---------------------------------------------------------------------
    # 9) Borehole table: read, filter, and map to grid
    # ---------------------------------------------------------------------
    df = pd.read_excel(PATHS["boreholes_xlsx"], sheet_name=PATHS["boreholes_sheet"])
    df = df.dropna(subset=[CFG.borehole_x_col, CFG.borehole_y_col]).copy()

    df["soil"] = pd.to_numeric(df[CFG.soil_col], errors="coerce")
    df["weather"] = pd.to_numeric(df[CFG.weather_col], errors="coerce")
    df["Final_Depth"] = pd.to_numeric(df.get(CFG.final_depth_col), errors="coerce")

    # Workflow-specific filter: keep boreholes with valid Final_Depth
    df = df.dropna(subset=["Final_Depth"]).copy()
    df["Final_Depth"] = df["Final_Depth"].clip(lower=0)

    df["soil_valid"] = df["soil"].notna() & (df["soil"] > 0)
    df["weather_valid"] = df["weather"].notna() & (df["weather"] > 0)
    df = df[df["soil_valid"] | df["weather_valid"]].copy()

    rad = CFG.patch // 2
    rows, cols = [], []
    for _, rec in df.iterrows():
        try:
            rr, cc = rowcol(ref_transform, float(rec[CFG.borehole_x_col]), float(rec[CFG.borehole_y_col]))
        except Exception:
            rr, cc = None, None

        if rr is not None and cc is not None and (rad <= rr < nrows - rad) and (rad <= cc < ncols - rad):
            rows.append(rr)
            cols.append(cc)
        else:
            rows.append(None)
            cols.append(None)

    df["r"], df["c"] = rows, cols
    df = df.dropna(subset=["r", "c"]).copy()
    df["r"] = df["r"].astype(int)
    df["c"] = df["c"].astype(int)

    df = df[mask_aoi[df["r"], df["c"]]]
    print(f"Usable boreholes: {len(df)}")

    df["y1"] = df["soil"].astype(np.float32)
    df["y2"] = df["weather"].astype(np.float32)
    df["mask1"] = df["soil_valid"].astype(np.float32)
    df["mask2"] = df["weather_valid"].astype(np.float32)

    df.loc[df["mask1"] < 0.5, "y1"] = 0.0
    df.loc[df["mask2"] < 0.5, "y2"] = 0.0

    if len(df) < 2:
        raise ValueError("Not enough usable boreholes after filtering (need at least 2).")

    # ---------------------------------------------------------------------
    # 10) DataLoaders (train/validation split)
    #     - train dataset returns rc for spatial loss
    #     - val dataset keeps original return format for eval/plotting modules
    # ---------------------------------------------------------------------
    n_total = len(df)
    all_indices = np.arange(n_total)
    rng = np.random.default_rng(CFG.seed)
    rng.shuffle(all_indices)

    train_size = int(CFG.train_ratio * n_total)
    train_size = max(1, min(train_size, n_total - 1))
    train_idx = all_indices[:train_size].tolist()
    val_idx = all_indices[train_size:].tolist()

    dataset_train = BoreholeDataset(
        df=df,
        arr_all=arr_all,
        fault_mask=fault_mask,
        patch=CFG.patch,
        augment=True,
        channel_mean=channel_mean,
        channel_std=channel_std,
        return_rc=True,
    )
    dataset_val = BoreholeDataset(
        df=df,
        arr_all=arr_all,
        fault_mask=fault_mask,
        patch=CFG.patch,
        augment=False,
        channel_mean=channel_mean,
        channel_std=channel_std,
        return_rc=False,
    )

    train_set = Subset(dataset_train, train_idx)
    val_set = Subset(dataset_val, val_idx)

    train_loader = DataLoader(train_set, batch_size=CFG.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=CFG.batch_size, shuffle=False, drop_last=False)

    boundary_dataset: Optional[BoundaryConstraintDataset] = None
    boundary_loader: Optional[DataLoader] = None

    if boundary_rows.size > 0:
        boundary_dataset = BoundaryConstraintDataset(
            rows=boundary_rows,
            cols=boundary_cols,
            targets=boundary_targets,
            quality=boundary_quality,
            arr_all=arr_all,
            patch=CFG.patch,
            channel_mean=channel_mean,
            channel_std=channel_std,
        )
        boundary_loader = DataLoader(
            boundary_dataset,
            batch_size=min(CFG.boundary_batch_size, max(1, len(boundary_dataset))),
            shuffle=True,
            drop_last=False,
        )

    # ---------------------------------------------------------------------
    # 11) Training
    # ---------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetRegressor(in_ch=arr_all.shape[0]).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_rmse = np.inf
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, CFG.epochs + 1):
        model.train()
        running_stats = []
        boundary_iter = iter(boundary_loader) if boundary_loader is not None else None

        for xb, yb, masks, same_masks, rcb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            masks = masks.to(device)
            same_masks = same_masks.to(device)  # (B, 1, H, W)
            rcb = rcb.to(device)                # (B, 2), [row, col]

            optimizer.zero_grad()

            pred_full = model(xb)
            loss_sup = compute_supervised_loss(pred_full, yb, masks, alpha=CFG.rel_loss_alpha)

            pred_masked = model(xb * same_masks)
            loss_cf = compute_cross_fault_consistency_loss(
                pred_full=pred_full,
                pred_masked=pred_masked,
                same_masks=same_masks,
            )

            # Build pair gating mask: line crossing fault => pair disallowed
            rc_np = np.rint(rcb.detach().cpu().numpy()).astype(np.int32)
            pair_allow_np = _build_pair_allow_mask(
                rc_batch=rc_np,
                fault_block_mask=fault_block_mask,
                pixel_size_x=pixel_size_x,
                pixel_size_y=pixel_size_y,
                cutoff_m=CFG.spatial_cutoff_m,
            )
            pair_allow_t = torch.from_numpy(pair_allow_np).to(device=device)

            loss_sp = compute_spatial_correlation_loss(
                pred=pred_full,
                masks=masks,
                rc=rcb,
                pixel_size_x=pixel_size_x,
                pixel_size_y=pixel_size_y,
                range_m=CFG.spatial_range_m,
                cutoff_m=CFG.spatial_cutoff_m,
                min_pairs=CFG.spatial_min_pairs,
                pair_allow=pair_allow_t,
            )

            loss_bc = torch.tensor(0.0, device=device)
            if boundary_iter is not None:
                try:
                    xb_b, yb_b, qb_b = next(boundary_iter)
                except StopIteration:
                    boundary_iter = iter(boundary_loader)
                    xb_b, yb_b, qb_b = next(boundary_iter)

                xb_b = xb_b.to(device)
                yb_b = yb_b.to(device)
                qb_b = qb_b.to(device)

                out_b = model(xb_b)
                loss_bc = compute_boundary_loss(
                    pred_soil=out_b[:, 0],
                    target=yb_b,
                    quality=qb_b,
                    cv=CFG.boundary_cv,
                    sigma_min=CFG.boundary_sigma_min,
                )

            total_loss = (
                loss_sup
                + CFG.cross_fault_lambda * loss_cf
                + CFG.spatial_lambda * loss_sp
            )
            if boundary_loader is not None:
                total_loss = total_loss + CFG.boundary_lambda * loss_bc

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.clip_norm)
            optimizer.step()

            running_stats.append(
                [
                    float(total_loss.item()),
                    float(loss_sup.item()),
                    float(loss_cf.item()),
                    float(loss_sp.item()),
                    float(loss_bc.item()),
                ]
            )

        val_metrics = evaluate_boreholes(model, val_loader, device=device)

        rmse_ref = None
        if val_metrics:
            rmse_list = []
            if "rmse_soil" in val_metrics:
                rmse_list.append(val_metrics["rmse_soil"])
            if "rmse_weather" in val_metrics:
                rmse_list.append(val_metrics["rmse_weather"])
            rmse_ref = float(np.mean(rmse_list)) if rmse_list else None

        if rmse_ref is not None:
            scheduler.step(rmse_ref)

        stats = np.asarray(running_stats, dtype=np.float64)
        loss_total_mean, loss_sup_mean, loss_cf_mean, loss_sp_mean, loss_bc_mean = stats.mean(axis=0)

        msg = (
            f"Epoch {epoch:03d} | "
            f"Loss={loss_total_mean:.4f} "
            f"(sup={loss_sup_mean:.4f}, "
            f"cf={loss_cf_mean:.4f}, λ_cf={CFG.cross_fault_lambda * loss_cf_mean:.4f}, "
            f"sp={loss_sp_mean:.4f}, λ_sp={CFG.spatial_lambda * loss_sp_mean:.4f}, "
            f"bc={loss_bc_mean:.4f}, λ_bc={CFG.boundary_lambda * loss_bc_mean:.4f})"
        )
        if val_metrics:
            msg += (
                f" | RMSE_soil={val_metrics.get('rmse_soil', float('nan')):.2f}, "
                f"RMSE_weather={val_metrics.get('rmse_weather', float('nan')):.2f}, "
                f"R2_soil={val_metrics.get('r2_soil', float('nan')):.3f}, "
                f"R2_weather={val_metrics.get('r2_weather', float('nan')):.3f}"
            )
        print(msg)

        # Early stopping based on the mean validation RMSE
        if rmse_ref is not None:
            if rmse_ref + 1e-6 < best_rmse:
                best_rmse = rmse_ref
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= CFG.patience:
                    print(f"Early stopping triggered (patience={CFG.patience}).")
                    break

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    if np.isfinite(best_rmse):
        print(f"Loaded best model (mean validation RMSE={best_rmse:.3f} m).")
    else:
        print("Loaded final model state (validation RMSE unavailable).")

    if boundary_dataset is not None and len(boundary_dataset) > 0:
        bc_metrics = evaluate_boundary_constraint(
            model, boundary_dataset, device=device, batch_size=CFG.boundary_batch_size
        )
        print(
            f"Boundary constraint eval: RMSE={bc_metrics.get('rmse', float('nan')):.2f} m, "
            f"R2={bc_metrics.get('r2', float('nan')):.3f}"
        )

    # ---------------------------------------------------------------------
    # 12) Save model and metadata
    # ---------------------------------------------------------------------
    model_name = "hk_interface_depth_unet_regressor"
    ckpt_path = os.path.join(PATHS["save_dir"], f"{model_name}_weights.pth")
    meta_path = os.path.join(PATHS["save_dir"], f"{model_name}_meta.npz")

    torch.save(
        {
            "model_state": best_state,
            "in_channels": arr_all.shape[0],
            "patch": CFG.patch,
            "geology_classes": geo_classes,
            "geology_field": CFG.geology_field,
            "spatial_lambda": CFG.spatial_lambda,
            "spatial_range_m": CFG.spatial_range_m,
            "spatial_cutoff_m": CFG.spatial_cutoff_m,
            "fault_block_buffer_px": CFG.fault_block_buffer_px,
        },
        ckpt_path,
    )
    print(f"Model weights saved: {ckpt_path}")

    np.savez_compressed(
        meta_path,
        channel_mean=channel_mean,
        channel_std=channel_std,
        transform=np.array(ref_transform).astype(np.float64),
        crs_wkt=ref_crs.to_wkt() if ref_crs else "",
        clip_min=CFG.clip_min,
        clip_max=CFG.clip_max,
        boundary_lambda=CFG.boundary_lambda,
        boundary_cv=CFG.boundary_cv,
        boundary_ring_width=CFG.boundary_ring_width,
        cross_fault_lambda=CFG.cross_fault_lambda,
        spatial_lambda=CFG.spatial_lambda,
        spatial_range_m=CFG.spatial_range_m,
        spatial_cutoff_m=CFG.spatial_cutoff_m,
        spatial_min_pairs=CFG.spatial_min_pairs,
        fault_block_buffer_px=CFG.fault_block_buffer_px,
        geology_classes=np.array(geo_classes, dtype=object),
    )
    print(f"Metadata saved: {meta_path}")

    # ---------------------------------------------------------------------
    # 13) Validation scatter plot
    # ---------------------------------------------------------------------
    scatter_plot(model, val_loader, device=device)

    # ---------------------------------------------------------------------
    # 14) Full-grid prediction and GeoTIFF export
    # ---------------------------------------------------------------------
    rad = CFG.patch // 2
    arr_pred_y1 = np.full((nrows, ncols), np.nan, dtype=np.float32)
    arr_pred_y2 = np.full((nrows, ncols), np.nan, dtype=np.float32)

    print("Running full-grid prediction ...")
    model.eval()

    with torch.no_grad():
        for r in range(rad, nrows - rad):
            patches = []
            for c in range(rad, ncols - rad):
                img = arr_all[:, r - rad : r + rad + 1, c - rad : c + rad + 1].copy()
                for i in range(img.shape[0]):
                    img[i] = (img[i] - channel_mean[i]) / channel_std[i]
                patches.append(img)

            patches_t = torch.tensor(np.asarray(patches), dtype=torch.float32, device=device)
            out = model(patches_t).cpu().numpy()

            out[:, 0] = np.clip(out[:, 0], CFG.clip_min, CFG.clip_max)
            out[:, 1] = np.maximum(out[:, 1], out[:, 0])
            out[:, 1] = np.clip(out[:, 1], CFG.clip_min, CFG.clip_max)

            arr_pred_y1[r, rad : ncols - rad] = out[:, 0].astype(np.float32)
            arr_pred_y2[r, rad : ncols - rad] = out[:, 1].astype(np.float32)

    # Mask edges and outside AOI
    for arr in (arr_pred_y1, arr_pred_y2):
        arr[:rad, :] = np.nan
        arr[-rad:, :] = np.nan
        arr[:, :rad] = np.nan
        arr[:, -rad:] = np.nan
        arr[~mask_aoi] = np.nan

    meta = ds_soil.meta.copy()
    meta.update(count=1, dtype="float32", compress="LZW")

    with rasterio.open(out_raw_y1, "w", **meta) as dst:
        dst.write(arr_pred_y1, 1)
    with rasterio.open(out_raw_y2, "w", **meta) as dst:
        dst.write(arr_pred_y2, 1)

    clip_raster_to_aoi(out_raw_y1, out_final_y1, aoi)
    clip_raster_to_aoi(out_raw_y2, out_final_y2, aoi)

    print("Final clipped outputs saved:")
    print(f"  Soil–rock interface: {out_final_y1}")
    print(f"  Weathered–bedrock interface: {out_final_y2}")


if __name__ == "__main__":
    main()