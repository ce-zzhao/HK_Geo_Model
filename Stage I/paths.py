# -*- coding: utf-8 -*-
"""
Dataset paths.

Edit these paths before running. The rest of the code assumes that all raster
and vector datasets can be projected to the reference CRS defined by the
IDW prior rasters.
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
    # Reference rasters
    "idw_soil": DATA_DIR / "idw_prior" / "soil_rock_depth_IDW_10m.tif",
    "idw_weather": DATA_DIR / "idw_prior" / "weather_solid_rock_depth_IDW_10m.tif",

    # DEM raster
    "dem": DATA_DIR / "dem" / "Whole_HK_DTM_5m.asc",

    # Geology polygons
    "geology_shp": DATA_DIR / "geology" / "HK_Geology.shp",

    # AOI boundary polygon
    "aoi_shp": DATA_DIR / "aoi" / "HK_Shape0.shp",

    # Faults vector layer
    "faults_shp": DATA_DIR / "geology" / "Geologic_Structure.shp",

    # Borehole table
    "boreholes_xlsx": DATA_DIR / "boreholes" / "borehole_interfaces.xlsx",
    "boreholes_sheet": "Sheet1",

    # Offshore rasters for boundary constraint
    "seabed": DATA_DIR / "offshore" / "seabed.tif",
    "quatbase": DATA_DIR / "offshore" / "Quatbase.tif",

    # Outputs
    "out_dir": RESULTS_DIR / "interfaces",
    "save_dir": MODEL_DIR,
}


# Convert Path objects to strings for compatibility with rasterio/geopandas/pandas
PATHS = {
    k: str(v) if isinstance(v, Path) else v
    for k, v in PATHS.items()
}