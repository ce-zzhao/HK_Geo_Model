# -*- coding: utf-8 -*-
"""
Stratigraphic condition classification (Hong Kong example).

This script trains a CNN-based multi-class classifier to predict stratigraphic
condition classes on a raster grid.

Main steps
----------
1) Build a reference grid from a condition prior raster
2) Assemble input channels: prior, geology one-hot, DEM, coordinates, fault mask
3) Prepare borehole patch samples within the AOI
4) Train a UNet classifier with cross-entropy, cross-fault consistency regularization,
   and spatial-correlation regularization
5) Export full-grid class and logits GeoTIFF outputs

Dependencies
------------
numpy, pandas, geopandas, rasterio, torch, sklearn, matplotlib (optional)
openpyxl is recommended for reading .xlsx with pandas.
"""

from __future__ import annotations

import copy
import os
from typing import Tuple

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import rowcol

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config import Config
from paths import PATHS
from seed import set_global_seed
from geo_raster import (
    apply_mask_nan,
    clip_raster_to_aoi,
    rasterize_geology_onehot,
    rasterize_mask,
    read_and_resample_multiband,
    replace_nodata_with_nan,
)
from datasets import BoreholePatchDataset
from model import UNetClassifier
from losses import (
    compute_cross_fault_consistency_loss,
    compute_spatial_correlation_loss_classification,
)
from evals import evaluate_classifier
from io_utils import predict_full_grid, write_class_and_logits_geotiff


CFG = Config()


def _build_aoi_mask(aoi_shp: str, ref_crs, out_shape: Tuple[int, int], ref_transform) -> Tuple[gpd.GeoDataFrame, np.ndarray]:
    """Read AOI polygon and rasterize it to a boolean mask on the reference grid."""
    aoi = gpd.read_file(aoi_shp).to_crs(ref_crs)
    mask_aoi = rasterize(
        [(geom, 1) for geom in aoi.geometry],
        out_shape=out_shape,
        transform=ref_transform,
        fill=0,
        dtype=np.uint8,
    ).astype(bool)
    return aoi, mask_aoi


def _binary_dilation_numpy(mask_bool: np.ndarray, iterations: int = 1) -> np.ndarray:
    """8-neighborhood binary dilation implemented with NumPy only."""
    out = mask_bool.astype(bool).copy()
    for _ in range(max(0, int(iterations))):
        h, w = out.shape
        p = np.pad(out, 1, mode="constant", constant_values=False)
        dil = np.zeros_like(out, dtype=bool)
        for dr in range(3):
            for dc in range(3):
                dil |= p[dr : dr + h, dc : dc + w]
        out = dil
    return out


def _line_crosses_fault(r0: int, c0: int, r1: int, c1: int, fault_block_mask: np.ndarray) -> bool:
    """Check whether the rasterized line segment between two pixels intersects fault mask."""
    steps = int(max(abs(r1 - r0), abs(c1 - c0)))
    if steps == 0:
        return bool(fault_block_mask[r0, c0])

    rr = np.rint(np.linspace(r0, r1, steps + 1)).astype(np.int32)
    cc = np.rint(np.linspace(c0, c1, steps + 1)).astype(np.int32)

    rr = np.clip(rr, 0, fault_block_mask.shape[0] - 1)
    cc = np.clip(cc, 0, fault_block_mask.shape[1] - 1)

    return bool(fault_block_mask[rr, cc].any())


def _build_pair_allow_mask(
    rc_batch: np.ndarray,         # (B,2) [row,col]
    fault_block_mask: np.ndarray, # (H,W) bool
    pixel_size_x: float,
    pixel_size_y: float,
    cutoff_m: float,
) -> np.ndarray:
    """
    Build pair gate mask for spatial loss.

    True  -> pair can contribute
    False -> pair is blocked because line crosses fault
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

            # Spatial cutoff will zero this pair anyway
            if dij_m > float(cutoff_m):
                continue

            allow = not _line_crosses_fault(r0, c0, r1, c1, fault_block_mask)
            out[i, j] = allow
            out[j, i] = allow

    np.fill_diagonal(out, True)
    return out


def _prepare_borehole_dataframe(
    *,
    xlsx_path: str,
    sheet: str,
    x_col: str,
    y_col: str,
    condition_col: str,
    class_values: Tuple[int, ...],
    ref_transform,
    mask_aoi: np.ndarray,
    patch: int,
) -> pd.DataFrame:
    """
    Read and filter boreholes, then map coordinates to raster (row, col).

    Only boreholes that:
    - have valid coordinates and a valid condition label
    - fall inside AOI
    - can support a full patch inside the raster bounds
    are retained.
    """
    df = pd.read_excel(xlsx_path, sheet_name=sheet)
    df = df.dropna(subset=[x_col, y_col]).copy()

    df["condition_raw"] = pd.to_numeric(df.get(condition_col), errors="coerce")
    df = df[df["condition_raw"].isin(list(class_values))].copy()

    nrows, ncols = mask_aoi.shape
    rad = patch // 2

    rr_list, cc_list = [], []
    for _, rec in df.iterrows():
        try:
            rr, cc = rowcol(ref_transform, float(rec[x_col]), float(rec[y_col]))
        except Exception:
            rr, cc = None, None

        if rr is not None and cc is not None and (rad <= rr < nrows - rad) and (rad <= cc < ncols - rad):
            rr_list.append(rr)
            cc_list.append(cc)
        else:
            rr_list.append(None)
            cc_list.append(None)

    df["r"], df["c"] = rr_list, cc_list
    df = df.dropna(subset=["r", "c"]).copy()
    df["r"] = df["r"].astype(int)
    df["c"] = df["c"].astype(int)

    df = df[mask_aoi[df["r"], df["c"]]].copy()
    return df


def main() -> None:
    set_global_seed(CFG.seed)

    os.makedirs(PATHS["out_dir"], exist_ok=True)
    os.makedirs(PATHS["save_dir"], exist_ok=True)

    # ------------------------------------------------------------------
    # 1) Reference grid from prior raster
    # ------------------------------------------------------------------
    ds_prior = rasterio.open(PATHS["condition_prior"])
    nrows, ncols = ds_prior.height, ds_prior.width
    ref_transform = ds_prior.transform
    ref_crs = ds_prior.crs
    pixel_size_x = abs(ref_transform.a)
    pixel_size_y = abs(ref_transform.e)

    print(f"Reference grid: {nrows} x {ncols}")
    print(
        f"Spatial settings: λ={CFG.spatial_lambda}, "
        f"range={CFG.spatial_range_m} m, cutoff={CFG.spatial_cutoff_m} m"
    )

    arr_prior = replace_nodata_with_nan(ds_prior.read(1).astype(np.float32), ds_prior)

    # ------------------------------------------------------------------
    # 2) DEM resampled to the reference grid
    # ------------------------------------------------------------------
    arr_dem = read_and_resample_multiband(
        PATHS["dem"], (nrows, ncols), ref_transform, ref_crs, resampling=Resampling.bilinear
    ).astype(np.float32)
    if arr_dem.shape[0] != 1:
        print(f"Warning: DEM has {arr_dem.shape[0]} bands; expected 1 band.")

    # ------------------------------------------------------------------
    # 3) AOI mask
    # ------------------------------------------------------------------
    aoi, mask_aoi = _build_aoi_mask(PATHS["aoi_shp"], ref_crs, (nrows, ncols), ref_transform)

    # ------------------------------------------------------------------
    # 4) Geology one-hot channels
    # ------------------------------------------------------------------
    arr_geo, geo_classes, _ = rasterize_geology_onehot(
        geology_path=PATHS["geology_shp"],
        field=PATHS["geology_field"],
        out_shape=(nrows, ncols),
        transform=ref_transform,
        crs=ref_crs,
        mask_aoi=mask_aoi,
        unknown_name=PATHS["geology_unknown_name"],
        all_touched=False,
    )
    print(f"Geology classes (including unknown): {arr_geo.shape[0]}")

    # ------------------------------------------------------------------
    # 5) Coordinate channels in [-1, 1]
    # ------------------------------------------------------------------
    arr_row = np.tile(np.arange(nrows, dtype=np.float32).reshape(-1, 1), (1, ncols))
    arr_col = np.tile(np.arange(ncols, dtype=np.float32), (nrows, 1))
    arr_row = 2.0 * (arr_row / max(nrows - 1, 1)) - 1.0
    arr_col = 2.0 * (arr_col / max(ncols - 1, 1)) - 1.0

    # ------------------------------------------------------------------
    # 6) Fault mask channel
    # ------------------------------------------------------------------
    faults = gpd.read_file(PATHS["faults_shp"]).to_crs(ref_crs)
    fault_mask = rasterize_mask(faults, (nrows, ncols), ref_transform)
    fault_mask &= mask_aoi
    fault_mask_float = fault_mask.astype(np.float32)

    if CFG.fault_block_buffer_px > 0:
        fault_block_mask = _binary_dilation_numpy(fault_mask, iterations=CFG.fault_block_buffer_px)
    else:
        fault_block_mask = fault_mask.copy()
    fault_block_mask &= mask_aoi

    print(
        f"Fault pixels: raw={int(fault_mask.sum())}, "
        f"blocked(after dilation)={int(fault_block_mask.sum())}, "
        f"buffer_px={CFG.fault_block_buffer_px}"
    )

    # ------------------------------------------------------------------
    # 7) Assemble all input channels
    # ------------------------------------------------------------------
    arr_prior = np.nan_to_num(apply_mask_nan(arr_prior, mask_aoi), nan=0.0, posinf=0.0, neginf=0.0)
    arr_dem = np.nan_to_num(apply_mask_nan(arr_dem, mask_aoi), nan=0.0, posinf=0.0, neginf=0.0)
    arr_geo = np.nan_to_num(arr_geo, nan=0.0, posinf=0.0, neginf=0.0)

    arr_all = np.concatenate(
        [
            arr_prior[np.newaxis, ...],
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

    # ------------------------------------------------------------------
    # 8) Borehole labels
    # ------------------------------------------------------------------
    class_values = tuple(int(v) for v in CFG.class_values)
    value_to_index = {v: i for i, v in enumerate(class_values)}
    n_classes = len(class_values)

    df = _prepare_borehole_dataframe(
        xlsx_path=PATHS["boreholes_xlsx"],
        sheet=PATHS["boreholes_sheet"],
        x_col=PATHS["borehole_x_col"],
        y_col=PATHS["borehole_y_col"],
        condition_col=PATHS["condition_col"],
        class_values=class_values,
        ref_transform=ref_transform,
        mask_aoi=mask_aoi,
        patch=CFG.patch,
    )
    print(f"Usable boreholes: {len(df)}")
    if len(df) < 2:
        raise ValueError("Not enough usable boreholes after filtering (need at least 2).")

    df["label_idx"] = df["condition_raw"].map(value_to_index).astype(int)

    # ------------------------------------------------------------------
    # 9) Train/validation split
    # ------------------------------------------------------------------
    n_total = len(df)
    indices = np.arange(n_total)
    rng = np.random.default_rng(CFG.seed)
    rng.shuffle(indices)

    train_size = int(CFG.train_ratio * n_total)
    train_size = max(1, min(train_size, n_total - 1))
    train_idx = indices[:train_size]
    val_idx = indices[train_size:]

    df_train = df.iloc[train_idx].copy()
    df_val = df.iloc[val_idx].copy()

    train_dataset = BoreholePatchDataset(
        df=df_train,
        arr_all=arr_all,
        fault_mask=fault_mask,
        patch=CFG.patch,
        augment=True,
        channel_mean=channel_mean,
        channel_std=channel_std,
        return_rc=True,
    )
    val_dataset = BoreholePatchDataset(
        df=df_val,
        arr_all=arr_all,
        fault_mask=fault_mask,
        patch=CFG.patch,
        augment=False,
        channel_mean=channel_mean,
        channel_std=channel_std,
        return_rc=False,
    )

    train_loader = DataLoader(train_dataset, batch_size=CFG.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=CFG.batch_size, shuffle=False, drop_last=False)

    # ------------------------------------------------------------------
    # 10) Model and optimization setup
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetClassifier(in_ch=arr_all.shape[0], n_classes=n_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    # ------------------------------------------------------------------
    # 11) Training loop with early stopping on validation macro-F1
    # ------------------------------------------------------------------
    best_macro_f1 = -np.inf
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, CFG.epochs + 1):
        model.train()
        batch_stats = []

        for xb, yb, same_masks, rcb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            same_masks = same_masks.to(device)
            rcb = rcb.to(device)

            optimizer.zero_grad()

            logits_full = model(xb)
            loss_ce = criterion(logits_full, yb)

            logits_masked = model(xb * same_masks)
            loss_cf = compute_cross_fault_consistency_loss(
                logits_full=logits_full,
                logits_masked=logits_masked,
                same_masks=same_masks,
            )

            rc_np = np.rint(rcb.detach().cpu().numpy()).astype(np.int32)
            pair_allow_np = _build_pair_allow_mask(
                rc_batch=rc_np,
                fault_block_mask=fault_block_mask,
                pixel_size_x=pixel_size_x,
                pixel_size_y=pixel_size_y,
                cutoff_m=CFG.spatial_cutoff_m,
            )
            pair_allow_t = torch.from_numpy(pair_allow_np).to(device=device)

            loss_sp = compute_spatial_correlation_loss_classification(
                logits=logits_full,
                rc=rcb,
                pixel_size_x=pixel_size_x,
                pixel_size_y=pixel_size_y,
                range_m=CFG.spatial_range_m,
                cutoff_m=CFG.spatial_cutoff_m,
                min_pairs=CFG.spatial_min_pairs,
                pair_allow=pair_allow_t,
            )

            loss_total = loss_ce + CFG.cross_fault_lambda * loss_cf + CFG.spatial_lambda * loss_sp
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG.clip_norm)
            optimizer.step()

            batch_stats.append([float(loss_total.item()), float(loss_ce.item()), float(loss_cf.item()), float(loss_sp.item())])

        val_metrics = evaluate_classifier(model, val_loader, device=device, criterion=criterion)
        if "loss" in val_metrics:
            scheduler.step(val_metrics["loss"])

        stats = np.asarray(batch_stats, dtype=np.float64)
        mean_total, mean_ce, mean_cf, mean_sp = stats.mean(axis=0)

        msg = (
            f"Epoch {epoch:03d} | TrainLoss={mean_total:.4f} "
            f"(CE={mean_ce:.4f}, CF={mean_cf:.4f}, SP={mean_sp:.4f}; "
            f"λCF={CFG.cross_fault_lambda:.2f}, λSP={CFG.spatial_lambda:.2f})"
        )
        if val_metrics:
            msg += (
                f" | ValLoss={val_metrics.get('loss', float('nan')):.4f}"
                f" | Acc={val_metrics.get('accuracy', float('nan')):.3f}"
                f" | MacroF1={val_metrics.get('macro_f1', float('nan')):.3f}"
            )
        print(msg)

        current_macro_f1 = val_metrics.get("macro_f1", -np.inf) if val_metrics else -np.inf
        if current_macro_f1 > best_macro_f1 + 1e-6:
            best_macro_f1 = current_macro_f1
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= CFG.patience:
                print(f"Early stopping triggered (patience={CFG.patience}).")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Loaded best model (validation MacroF1={best_macro_f1:.3f}).")

    # ------------------------------------------------------------------
    # 12) Save model weights and metadata
    # ------------------------------------------------------------------
    model_name = "hk_condition_unet_classifier"
    weights_path = os.path.join(PATHS["save_dir"], f"{model_name}_weights.pth")
    meta_path = os.path.join(PATHS["save_dir"], f"{model_name}_meta.npz")

    weights_to_save = best_state if best_state is not None else model.state_dict()

    torch.save(
        {
            "model_state": weights_to_save,
            "in_channels": arr_all.shape[0],
            "patch": CFG.patch,
            "num_classes": n_classes,
            "class_values": list(class_values),
            "cross_fault_lambda": CFG.cross_fault_lambda,
            "spatial_lambda": CFG.spatial_lambda,
            "spatial_range_m": CFG.spatial_range_m,
            "spatial_cutoff_m": CFG.spatial_cutoff_m,
            "spatial_min_pairs": CFG.spatial_min_pairs,
            "fault_block_buffer_px": CFG.fault_block_buffer_px,
            "geology_classes": geo_classes,
            "geology_field": PATHS["geology_field"],
        },
        weights_path,
    )
    print(f"Model weights saved: {weights_path}")

    np.savez_compressed(
        meta_path,
        channel_mean=channel_mean,
        channel_std=channel_std,
        transform=np.array(ref_transform).astype(np.float64),
        crs_wkt=ref_crs.to_wkt() if ref_crs else "",
        grid_shape=(nrows, ncols),
        cross_fault_lambda=CFG.cross_fault_lambda,
        spatial_lambda=CFG.spatial_lambda,
        spatial_range_m=CFG.spatial_range_m,
        spatial_cutoff_m=CFG.spatial_cutoff_m,
        spatial_min_pairs=CFG.spatial_min_pairs,
        fault_block_buffer_px=CFG.fault_block_buffer_px,
        class_values=np.array(class_values, dtype=np.int32),
        geology_classes=np.array(geo_classes, dtype=object),
    )
    print(f"Metadata saved: {meta_path}")

    # ------------------------------------------------------------------
    # 13) Full-grid inference and GeoTIFF export
    # ------------------------------------------------------------------
    out_class = os.path.join(PATHS["out_dir"], "condition_cnn_class.tif")
    out_logits = os.path.join(PATHS["out_dir"], "condition_cnn_logits.tif")
    out_class_clip = os.path.join(PATHS["out_dir"], "condition_cnn_class_clipped.tif")
    out_logits_clip = os.path.join(PATHS["out_dir"], "condition_cnn_logits_clipped.tif")

    print("Running full-grid prediction ...")
    pred = predict_full_grid(
        model,
        arr_all=arr_all,
        channel_mean=channel_mean,
        channel_std=channel_std,
        device=device,
        patch=CFG.patch,
        mask_aoi=mask_aoi,
        class_values=class_values,
    )

    write_class_and_logits_geotiff(
        ref_ds=ds_prior,
        out_class_path=out_class,
        out_logits_path=out_logits,
        class_arr=pred["class"],
        logits_arr=pred["logits"],
    )

    clip_raster_to_aoi(out_class, out_class_clip, aoi, filled=True)
    clip_raster_to_aoi(out_logits, out_logits_clip, aoi, filled=True)

    print("Outputs saved:")
    print(f"  Class raster (raw):      {out_class}")
    print(f"  Class raster (clipped):  {out_class_clip}")
    print(f"  Logits raster (raw):     {out_logits}")
    print(f"  Logits raster (clipped): {out_logits_clip}")


if __name__ == "__main__":
    main()