"""
Bayesian local refinement with a density-corrected kNN likelihood and raster-based priors.

This script:
  1) Builds a regular 2D grid within a ROI polygon.
  2) Samples DEM and interface-depth rasters onto the grid and converts depths to interface elevations.
  3) Constructs depth-dependent prior probabilities for five lithology classes.
  4) Trains a density-corrected kNN classifier on borehole intervals (features: X, Y, depth).
  5) Predicts class likelihoods on a 3D voxel grid (z, y, x), updates priors via Bayes' rule,
     and exports posterior probabilities and the most probable class to NetCDF.

Lithology classes
-----------------
1: Fill
2: Colluvium
3: Grade V rock
4: Grade IV rock
5: Solid rock

Dependencies:
  numpy, pandas, geopandas, rasterio, shapely, scikit-learn, scipy, netCDF4, tqdm
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from collections import Counter
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.crs import CRS
from shapely.geometry import Point
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import norm
from netCDF4 import Dataset
from tqdm import tqdm


# =============================================================================
# Configuration
# =============================================================================

@dataclass(frozen=True)
class Config:
    """Runtime configuration.

    Paths are placeholders. For journal submission, keep them generic and let users
    point to their own data via environment variables or local edits.
    """
    # Spatial reference and grid resolution
    crs_epsg: int = 2326          # Example: Hong Kong 1980 Grid
    h_res_m: float = 1.0          # horizontal resolution (m)
    v_res_m: float = 0.5          # vertical resolution (m)
    z_min_m: float = -20.0        # minimum elevation of model domain (m)

    # Borehole feature scaling for numerical stability
    xy_scale: float = 20.0

    # Prior uncertainty coefficient of variation for interface elevation
    prior_cv: float = 0.2

    # kNN settings
    knn_neighbors: int = 15
    knn_alpha: float = 2.0        # distance exponent
    knn_beta: float = 1.0         # density exponent
    density_bandwidth: float = 10.0
    test_size: float = 0.30
    random_state: int = 42

    # Performance / memory
    proba_batch_size: int = 200_000

    # Number of lithology classes
    n_classes: int = 5

    # Output
    output_nc: str = os.environ.get("MODEL_OUTPUT_NC", r"./outputs/model_posterior.nc")

    # Inputs
    shp_file: str = os.environ.get("ROI_SHP", r"./data/roi/roi_boundary.shp")
    dem_file: str = os.environ.get("DEM_RASTER", r"./data/rasters/dem.asc")
    soil_depth_file: str = os.environ.get("SOIL_ROCK_DEPTH", r"./data/rasters/soil_rock_depth.tif")
    weather_depth_file: str = os.environ.get("WEATHER_SRK_DEPTH", r"./data/rasters/weather_solid_depth.tif")
    borehole_csv: str = os.environ.get("BOREHOLE_CSV", r"./data/boreholes/boreholes.csv")


CONFIG = Config()


# =============================================================================
# Density-corrected kNN
# =============================================================================

class FastDensityCorrectedKNN(KNeighborsClassifier):
    """kNN with multiplicative weighting by inverse distance and inverse local density.

    Weight for neighbor j of query x:
        w_j = 1 / (d_j + eps)^alpha * 1 / (rho_j + eps)^beta

    where rho_j is the number of training points within a fixed radius around x_j.
    """

    def __init__(
        self,
        n_neighbors: int = 15,
        alpha: float = 2.0,
        beta: float = 1.0,
        density_bandwidth: float = 10.0,
        density_cache: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(n_neighbors=n_neighbors, algorithm="kd_tree", **kwargs)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.density_bandwidth = float(density_bandwidth)
        self.density_cache = density_cache

    @staticmethod
    def _safe_eps() -> float:
        return 1e-8

    def _compute_local_density(self, X: np.ndarray) -> np.ndarray:
        """Estimate local point density as neighbor counts within a fixed radius."""
        nbrs = NearestNeighbors(radius=self.density_bandwidth, algorithm="kd_tree")
        nbrs.fit(X)
        neighbor_indices = nbrs.radius_neighbors(X, return_distance=False)
        density = np.array([len(idx) for idx in neighbor_indices], dtype=np.float32)
        return density + self._safe_eps()

    def fit(self, X, y):
        self.X_train_ = np.asarray(X)
        self.y_train_ = np.asarray(y)

        if self.density_cache and os.path.exists(self.density_cache):
            print(f"[INFO] Loading density cache: {self.density_cache}")
            self.density_ = np.load(self.density_cache)
        else:
            print("[INFO] Computing local densities for density-corrected weighting...")
            self.density_ = self._compute_local_density(self.X_train_)
            if self.density_cache:
                os.makedirs(os.path.dirname(self.density_cache), exist_ok=True)
                np.save(self.density_cache, self.density_)
                print(f"[INFO] Saved density cache: {self.density_cache}")

        return super().fit(X, y)

    def _neighbor_weights(self, distances: np.ndarray, indices: np.ndarray) -> np.ndarray:
        eps = self._safe_eps()
        densities_neighbors = self.density_[indices]
        dist_weight = 1.0 / np.power(distances + eps, self.alpha)
        density_weight = 1.0 / np.power(densities_neighbors + eps, self.beta)
        return dist_weight * density_weight

    def predict(self, X):
        X = np.asarray(X)
        distances, indices = self.kneighbors(X)
        weights = self._neighbor_weights(distances, indices)

        predictions = []
        for idx_row, w_row in zip(indices, weights):
            votes = {}
            for neighbor_idx, w in zip(idx_row, w_row):
                cls = self.y_train_[neighbor_idx]
                votes[cls] = votes.get(cls, 0.0) + float(w)
            predictions.append(max(votes.items(), key=lambda kv: kv[1])[0])

        return np.asarray(predictions)

    def predict_proba(self, X):
        X = np.asarray(X)
        distances, indices = self.kneighbors(X)
        weights = self._neighbor_weights(distances, indices)

        n_classes = len(self.classes_)
        proba = np.zeros((X.shape[0], n_classes), dtype=np.float64)
        class_to_idx = {cls: idx for idx, cls in enumerate(self.classes_)}

        for row_id, (idx_row, w_row) in enumerate(zip(indices, weights)):
            for neighbor_idx, w in zip(idx_row, w_row):
                cls = self.y_train_[neighbor_idx]
                proba[row_id, class_to_idx[cls]] += float(w)

            s = proba[row_id].sum()
            if s > 0:
                proba[row_id] /= s

        return proba


# =============================================================================
# Raster utilities
# =============================================================================

def read_raster_as_grid(
    path: str,
    xs: np.ndarray,
    ys: np.ndarray,
    target_epsg: int,
    assume_epsg_if_missing: Optional[int] = None,
) -> np.ma.MaskedArray:
    """Sample a raster at (xs, ys) grid cell centers.

    The raster CRS must match `target_epsg`. If the raster has no CRS and
    `assume_epsg_if_missing` is provided, it is assumed to be that EPSG.
    """
    with rasterio.open(path) as src:
        raster_crs = src.crs
        if raster_crs is None:
            if assume_epsg_if_missing is None:
                raise ValueError(
                    f"Raster '{path}' has no CRS. Please define CRS in the file or "
                    f"pass assume_epsg_if_missing."
                )
            raster_crs = CRS.from_epsg(assume_epsg_if_missing)
            print(f"[WARN] Raster has no CRS. Assuming EPSG:{assume_epsg_if_missing} for '{path}'.")

        raster_epsg = raster_crs.to_epsg()
        if raster_epsg != target_epsg:
            raise ValueError(
                f"CRS mismatch for '{path}': raster EPSG:{raster_epsg} vs target EPSG:{target_epsg}. "
                "Please reproject inputs to a common CRS."
            )

        xv, yv = np.meshgrid(xs, ys)
        coords = np.column_stack([xv.ravel(), yv.ravel()])
        samples = np.array(list(src.sample(coords))).reshape(len(ys), len(xs))

        arr = np.asarray(samples, dtype=np.float32)
        return np.ma.array(arr, mask=~np.isfinite(arr))


# =============================================================================
# Priors
# =============================================================================

def compute_priors(
    z_levels: np.ndarray,
    soil_interface_elev: np.ndarray,
    weather_interface_elev: np.ndarray,
    cv: float = 0.2,
) -> np.ndarray:
    """Compute depth-dependent priors for five classes.

    Classes:
      0: Fill
      1: Colluvium
      2: Grade V rock
      3: Grade IV rock
      4: Solid rock

    The prior is constructed using Gaussian uncertainty around the interface elevations:
      p_soil(z)     = CDF_soil(z)
      p_weather(z)  = CDF_weather(z)

    Then:
      p_fill + p_colluvium share the soil probability:
          p_fill      = 0.5 * p_soil
          p_colluvium = 0.5 * p_soil

      The original weathered-rock interval probability is split evenly:
          p_grade_v   = 0.5 * clip(p_weather - p_soil, 0, 1)
          p_grade_iv  = 0.5 * clip(p_weather - p_soil, 0, 1)

      Solid rock:
          p_solid     = clip(1 - p_weather, 0, 1)

    Finally, probabilities are normalized to sum to 1.
    """
    z_levels = np.asarray(z_levels, dtype=np.float32)
    soil_mu = np.asarray(soil_interface_elev, dtype=np.float32)
    weather_mu = np.asarray(weather_interface_elev, dtype=np.float32)

    ny, nx = soil_mu.shape
    priors = np.zeros((5, len(z_levels), ny, nx), dtype=np.float32)

    soil_sigma = np.abs(soil_mu) * cv
    weather_sigma = np.abs(weather_mu) * cv
    soil_sigma = np.where(soil_sigma == 0, cv, soil_sigma)
    weather_sigma = np.where(weather_sigma == 0, cv, weather_sigma)

    soil_norm = norm(loc=soil_mu, scale=soil_sigma)
    weather_norm = norm(loc=weather_mu, scale=weather_sigma)

    for k, z in enumerate(z_levels):
        p_soil = soil_norm.cdf(z)
        p_weather = weather_norm.cdf(z)

        p_weathered = np.clip(p_weather - p_soil, 0.0, 1.0)
        p_solid = np.clip(1.0 - p_weather, 0.0, 1.0)
        p_soil = np.clip(p_soil, 0.0, 1.0)

        priors[0, k] = 0.5 * p_soil
        priors[1, k] = 0.5 * p_soil
        priors[2, k] = 0.5 * p_weathered
        priors[3, k] = 0.5 * p_weathered
        priors[4, k] = p_solid

        s = np.sum(priors[:, k], axis=0)
        s = np.where(s == 0, 1.0, s)
        priors[:, k] /= s

    return priors


# =============================================================================
# Borehole preprocessing
# =============================================================================

def merge_adjacent_intervals(df: pd.DataFrame) -> pd.DataFrame:
    """Merge consecutive intervals with identical lithology code within each Location ID.

    Expected columns:
      - 'Location ID'
      - 'Depth Top'
      - 'Depth Base'
      - 'Legend Code'
    """
    merged_rows: List[pd.Series] = []

    sort_cols = ["Location ID", "Depth Top"]
    for loc_id, group in df.sort_values(sort_cols).groupby("Location ID"):
        prev = None
        for _, row in group.iterrows():
            if prev is not None and row["Legend Code"] == prev["Legend Code"]:
                prev["Depth Base"] = row["Depth Base"]
            else:
                if prev is not None:
                    merged_rows.append(prev)
                prev = row.copy()
        if prev is not None:
            merged_rows.append(prev)

    return pd.DataFrame(merged_rows)


def borehole_intervals_to_samples(
    bh_df: pd.DataFrame,
    xy_scale: float,
    min_thickness_m: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert borehole intervals into point samples at intermediate depths.

    Features:
      [X/xy_scale, Y/xy_scale, depth_from_ground_surface]

    Label:
      integer lithology code from 'Legend Code'

    Expected lithology codes:
      1: Fill
      2: Colluvium
      3: Grade V rock
      4: Grade IV rock
      5: Solid rock
    """
    feature_list: List[List[float]] = []
    label_list: List[int] = []

    valid_codes = {1, 2, 3, 4, 5}

    for _, v in bh_df.iterrows():
        code = int(v["Legend Code"])
        if code not in valid_codes:
            continue

        thickness = float(v["Depth Base"] - v["Depth Top"])
        if thickness < min_thickness_m:
            continue

        npts = max(1, int(round(thickness)))
        for idx in range(1, npts + 1):
            depth_point = float(v["Depth Top"] + thickness * idx / (npts + 1))
            feature_list.append([float(v["Easting"]) / xy_scale, float(v["Northing"]) / xy_scale, depth_point])
            label_list.append(code)

    X = np.asarray(feature_list, dtype=np.float32)
    y = np.asarray(label_list, dtype=np.int32)
    return X, y


def expand_knn_proba_to_all_classes(
    proba: np.ndarray,
    classes: np.ndarray,
    n_classes: int = 5,
) -> np.ndarray:
    """Expand kNN probabilities to fixed class order 1..n_classes.

    sklearn's predict_proba returns columns only for classes observed during fit.
    This function maps them into a fixed array with columns:

      0 -> class 1
      1 -> class 2
      2 -> class 3
      3 -> class 4
      4 -> class 5

    Missing classes receive probability 0 before later epsilon stabilization.
    """
    out = np.zeros((proba.shape[0], n_classes), dtype=np.float32)

    for col_idx, cls in enumerate(classes):
        cls_int = int(cls)
        if 1 <= cls_int <= n_classes:
            out[:, cls_int - 1] = proba[:, col_idx].astype(np.float32)

    return out


# =============================================================================
# Main workflow
# =============================================================================

def main(cfg: Config) -> None:
    os.makedirs(os.path.dirname(cfg.output_nc) or ".", exist_ok=True)
    density_cache_path = os.path.join(os.path.dirname(cfg.output_nc) or ".", f"density_cache_epsg{cfg.crs_epsg}.npy")

    # -------------------------------------------------------------------------
    # 1) Read ROI and build horizontal grid
    # -------------------------------------------------------------------------
    roi = gpd.read_file(cfg.shp_file).to_crs(epsg=cfg.crs_epsg)
    roi_polygon = roi.unary_union
    xmin, ymin, xmax, ymax = roi_polygon.bounds

    xs = np.arange(xmin, xmax + cfg.h_res_m, cfg.h_res_m, dtype=np.float32)
    ys = np.arange(ymin, ymax + cfg.h_res_m, cfg.h_res_m, dtype=np.float32)
    nx, ny = len(xs), len(ys)

    print(f"[INFO] Grid size: nx={nx}, ny={ny}, dx={cfg.h_res_m} m")

    # -------------------------------------------------------------------------
    # 2) Read rasters and convert interface depths to elevations
    # -------------------------------------------------------------------------
    dem = read_raster_as_grid(cfg.dem_file, xs, ys, target_epsg=cfg.crs_epsg, assume_epsg_if_missing=cfg.crs_epsg)
    soil_depth = read_raster_as_grid(
        cfg.soil_depth_file, xs, ys, target_epsg=cfg.crs_epsg, assume_epsg_if_missing=cfg.crs_epsg
    )
    weather_depth = read_raster_as_grid(
        cfg.weather_depth_file, xs, ys, target_epsg=cfg.crs_epsg, assume_epsg_if_missing=cfg.crs_epsg
    )

    dem_arr = dem.astype(np.float32).filled(np.nan)
    soil_interface = dem - soil_depth
    weather_interface = dem - weather_depth

    # -------------------------------------------------------------------------
    # 3) Build vertical levels as absolute elevation
    # -------------------------------------------------------------------------
    z_top = float(np.ceil(np.nanmax(dem_arr)))
    zs = np.arange(cfg.z_min_m, z_top + cfg.v_res_m, cfg.v_res_m, dtype=np.float32)
    nz = len(zs)

    print(f"[INFO] Vertical levels: nz={nz}, z_min={cfg.z_min_m} m, z_max={z_top} m, dz={cfg.v_res_m} m")

    # -------------------------------------------------------------------------
    # 4) Compute five-class priors and stabilize
    # -------------------------------------------------------------------------
    priors = compute_priors(zs, soil_interface, weather_interface, cv=cfg.prior_cv)

    eps = 1e-6
    priors = priors + eps
    priors /= np.sum(priors, axis=0, keepdims=True)

    # -------------------------------------------------------------------------
    # 5) Borehole preprocessing and kNN training
    # -------------------------------------------------------------------------
    df_raw = pd.read_csv(cfg.borehole_csv)

    required_cols = {"Easting", "Northing", "Location ID", "Depth Top", "Depth Base", "Legend Code"}
    missing = required_cols - set(df_raw.columns)
    if missing:
        raise ValueError(f"Missing columns in borehole CSV: {sorted(missing)}")

    geometry = gpd.points_from_xy(df_raw["Easting"], df_raw["Northing"])
    bh_gdf = gpd.GeoDataFrame(df_raw, geometry=geometry, crs=f"EPSG:{cfg.crs_epsg}")

    n_before = len(bh_gdf)
    bh_gdf = bh_gdf[bh_gdf.geometry.within(roi_polygon)].copy()
    n_after = len(bh_gdf)
    print(f"[INFO] Borehole records: before ROI filter={n_before}, within ROI={n_after}")

    if n_after == 0:
        raise ValueError(
            "No borehole records were found inside the ROI. "
            "Please verify the ROI geometry and that borehole coordinates/CRS match."
        )

    bh_df = merge_adjacent_intervals(pd.DataFrame(bh_gdf.drop(columns="geometry")))
    X, y = borehole_intervals_to_samples(bh_df, xy_scale=cfg.xy_scale)

    if len(X) == 0:
        raise ValueError("No training samples were generated from borehole intervals.")

    observed_classes = sorted(np.unique(y).astype(int).tolist())
    print(f"[INFO] Training samples: n={len(X)}")
    print(f"[INFO] Class counts: {dict(Counter(y))}")
    print(f"[INFO] Observed classes: {observed_classes}")

    required_classes = {1, 2, 3, 4, 5}
    missing_classes = required_classes - set(observed_classes)
    if missing_classes:
        print(
            f"[WARN] Missing classes in training data: {sorted(missing_classes)}. "
            "Their kNN likelihood will be zero before epsilon stabilization."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.test_size,
        stratify=y if len(np.unique(y)) > 1 else None,
        random_state=cfg.random_state,
    )

    knn_pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "knn",
                FastDensityCorrectedKNN(
                    n_neighbors=cfg.knn_neighbors,
                    alpha=cfg.knn_alpha,
                    beta=cfg.knn_beta,
                    density_bandwidth=cfg.density_bandwidth,
                    density_cache=density_cache_path,
                    metric="minkowski",
                    p=2,
                ),
            ),
        ]
    )

    knn_pipe.fit(X_train, y_train)
    y_pred = knn_pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"[INFO] Test Accuracy: {acc:.3f}")
    print(f"[INFO] Test Macro F1: {macro_f1:.3f}")

    # -------------------------------------------------------------------------
    # 6) Build ROI mask on grid and predict likelihoods for voxels below DEM
    # -------------------------------------------------------------------------
    xv, yv = np.meshgrid(xs, ys)
    flat_coords = np.column_stack([xv.ravel(), yv.ravel()])

    points_geom = gpd.GeoSeries([Point(xy) for xy in flat_coords], crs=f"EPSG:{cfg.crs_epsg}")
    roi_mask = points_geom.within(roi_polygon).to_numpy().reshape(ny, nx)

    valid_xy = roi_mask & np.isfinite(dem_arr)

    grid_feats: List[List[float]] = []
    grid_index: List[Tuple[int, int, int]] = []

    for j in range(ny):
        for i in range(nx):
            if not valid_xy[j, i]:
                continue

            dem_val = float(dem_arr[j, i])
            top_k = int(np.searchsorted(zs, dem_val, side="right"))

            for k in range(top_k):
                depth_from_surface = max(dem_val - float(zs[k]), 0.0)
                grid_feats.append([float(xs[i]) / cfg.xy_scale, float(ys[j]) / cfg.xy_scale, depth_from_surface])
                grid_index.append((k, j, i))

    grid_feats_arr = np.asarray(grid_feats, dtype=np.float32)
    print(f"[INFO] Voxel queries: n={len(grid_feats_arr)}")

    likelihoods = np.zeros((len(grid_feats_arr), cfg.n_classes), dtype=np.float32)

    knn_model = knn_pipe.named_steps["knn"]
    knn_classes = knn_model.classes_

    for start in tqdm(range(0, len(grid_feats_arr), cfg.proba_batch_size), desc="Predicting kNN likelihoods"):
        end = min(start + cfg.proba_batch_size, len(grid_feats_arr))
        proba_batch = knn_pipe.predict_proba(grid_feats_arr[start:end])
        likelihoods[start:end] = expand_knn_proba_to_all_classes(
            proba=proba_batch,
            classes=knn_classes,
            n_classes=cfg.n_classes,
        )

    likelihoods = likelihoods + eps
    likelihoods /= np.sum(likelihoods, axis=1, keepdims=True)

    # -------------------------------------------------------------------------
    # 7) Bayesian update: posterior ∝ prior * likelihood
    # -------------------------------------------------------------------------
    posterior = np.full((cfg.n_classes, nz, ny, nx), np.nan, dtype=np.float32)
    entropy = np.full((nz, ny, nx), np.nan, dtype=np.float32)
    lithology = np.full((nz, ny, nx), -9999, dtype=np.int16)

    log_eps = 1e-12
    tie_eps = 1e-9

    for idx, (k, j, i) in enumerate(grid_index):
        prior_vec = priors[:, k, j, i]
        like_vec = likelihoods[idx]

        post = prior_vec * like_vec
        s = float(np.sum(post))

        if (s <= 0.0) or (not np.isfinite(s)):
            post = (prior_vec + eps) * (like_vec + eps)
            s = float(np.sum(post))

        if (s <= 0.0) or (not np.isfinite(s)):
            continue

        post = post / s
        posterior[:, k, j, i] = post

        entropy[k, j, i] = -float(np.sum(post * np.log(post + log_eps)))

        # Lithology class numbers are 1..5
        post_for_argmax = post + tie_eps * np.arange(len(post), dtype=np.float32)
        lithology[k, j, i] = np.int16(int(np.argmax(post_for_argmax)) + 1)

    # -------------------------------------------------------------------------
    # 8) Write NetCDF output, z is absolute elevation
    # -------------------------------------------------------------------------
    with Dataset(cfg.output_nc, "w", format="NETCDF4") as nc:
        nc.createDimension("z", nz)
        nc.createDimension("y", ny)
        nc.createDimension("x", nx)

        z_var = nc.createVariable("z", np.float32, ("z",))
        y_var = nc.createVariable("y", np.float32, ("y",))
        x_var = nc.createVariable("x", np.float32, ("x",))

        z_var.units = "m"
        y_var.units = "m"
        x_var.units = "m"
        z_var[:] = zs
        y_var[:] = ys
        x_var[:] = xs

        fill_lith = np.int16(-9999)
        fill_float = np.float32(-9999.0)

        lith_var = nc.createVariable("Lithology", "i2", ("z", "y", "x"), fill_value=fill_lith)

        p1_var = nc.createVariable("prob_fill", np.float32, ("z", "y", "x"), fill_value=fill_float)
        p2_var = nc.createVariable("prob_colluvium", np.float32, ("z", "y", "x"), fill_value=fill_float)
        p3_var = nc.createVariable("prob_grade_v_rock", np.float32, ("z", "y", "x"), fill_value=fill_float)
        p4_var = nc.createVariable("prob_grade_iv_rock", np.float32, ("z", "y", "x"), fill_value=fill_float)
        p5_var = nc.createVariable("prob_solid_rock", np.float32, ("z", "y", "x"), fill_value=fill_float)

        entro_var = nc.createVariable("entropy", np.float32, ("z", "y", "x"), fill_value=fill_float)

        lith_var.long_name = (
            "Most probable lithology "
            "(1=Fill, 2=Colluvium, 3=Grade V rock, 4=Grade IV rock, 5=Solid rock)"
        )
        p1_var.long_name = "Posterior probability of Fill"
        p2_var.long_name = "Posterior probability of Colluvium"
        p3_var.long_name = "Posterior probability of Grade V rock"
        p4_var.long_name = "Posterior probability of Grade IV rock"
        p5_var.long_name = "Posterior probability of Solid rock"
        entro_var.long_name = "Information entropy of the posterior distribution"

        lith_var[:] = lithology.astype(np.int16)
        p1_var[:] = posterior[0]
        p2_var[:] = posterior[1]
        p3_var[:] = posterior[2]
        p4_var[:] = posterior[3]
        p5_var[:] = posterior[4]
        entro_var[:] = entropy

        nc.setncattr("crs_epsg", cfg.crs_epsg)
        nc.setncattr("horizontal_resolution_m", cfg.h_res_m)
        nc.setncattr("vertical_resolution_m", cfg.v_res_m)
        nc.setncattr("z_min_m", cfg.z_min_m)

        nc.setncattr("number_of_lithology_classes", cfg.n_classes)
        nc.setncattr("class_1", "Fill")
        nc.setncattr("class_2", "Colluvium")
        nc.setncattr("class_3", "Grade V rock")
        nc.setncattr("class_4", "Grade IV rock")
        nc.setncattr("class_5", "Solid rock")

        nc.setncattr("knn_neighbors", cfg.knn_neighbors)
        nc.setncattr("knn_alpha", cfg.knn_alpha)
        nc.setncattr("knn_beta", cfg.knn_beta)
        nc.setncattr("density_bandwidth", cfg.density_bandwidth)
        nc.setncattr("prior_cv", cfg.prior_cv)
        nc.setncattr("test_accuracy", float(acc))
        nc.setncattr("test_macro_f1", float(macro_f1))

    print(f"[INFO] NetCDF written: {cfg.output_nc}")
    print(f"[INFO] Final metrics: Accuracy={acc:.3f}, MacroF1={macro_f1:.3f}")


if __name__ == "__main__":
    main(CONFIG)