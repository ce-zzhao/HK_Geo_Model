# -*- coding: utf-8 -*-
"""
Dataset and output paths.

Edit PATHS before running.
"""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(
    os.environ.get("HK3D_PROJECT_ROOT", Path(__file__).resolve().parent)
).resolve()

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_DIR = PROJECT_ROOT / "models"


PATHS = {
    # Reference raster, defines the working grid
    "condition_prior": DATA_DIR / "idw_prior" / "condition_IDW_10m.tif",

    # Geology polygons
    "geology_shp": DATA_DIR / "geology" / "HK_Geology.shp",
    "geology_field": "Main_Rock_",
    "geology_unknown_name": "__unknown__",

    # DEM raster
    "dem": DATA_DIR / "dem" / "Whole_HK_DTM_5m.asc",

    # Faults vector layer
    "faults_shp": DATA_DIR / "geology" / "Geologic_Structure.shp",

    # AOI boundary polygon
    "aoi_shp": DATA_DIR / "aoi" / "HK_Shape0.shp",

    # Borehole table
    "boreholes_xlsx": DATA_DIR / "boreholes" / "borehole_interfaces.xlsx",
    "boreholes_sheet": "Sheet1",
    "borehole_x_col": "HOLE_NATE",
    "borehole_y_col": "HOLE_NATN",
    "condition_col": "condition",

    # Outputs
    "out_dir": RESULTS_DIR / "interfaces",
    "save_dir": MODEL_DIR,
}


# Convert Path objects to strings for compatibility with rasterio/geopandas/pandas
PATHS = {
    key: str(value) if isinstance(value, Path) else value
    for key, value in PATHS.items()
}