"""GEDI L4A footprint pairing for the map figure (make_map_figure.py imports paired_samples).

paired_samples(tile, models) returns the GEDI reference values and every map's prediction at the same
cells: one median 2020 GEDI value per 10 m Sentinel-2 cell, every map sampled at the cell centre, inside
the tile's display window, WorldCover water masked, and valid in all the paired maps. The per-panel RMSEs
of the map figure are computed on exactly these cells.
"""
import json

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as warp_transform

# --- paths / conventions -------------------------------------------------------------------------
# Inputs come from the data record's figure_inputs/prediction_maps/ ($AGBD_FIGURE_INPUTS, see config.sh):
# one folder per tile, every raster cropped to the tile's AEF window, plus bboxes.json (paths in it are
# relative to MAPS_DIR). The crops were checked to give bitwise-identical samples and the published RMSE / n.
import sys
from os.path import join as _join, dirname as _dirname, abspath as _abspath
sys.path.insert(0, _dirname(_dirname(_dirname(_abspath(__file__)))))
from config import FIGURE_INPUTS
MAPS_DIR = _join(FIGURE_INPUTS, "prediction_maps")
WC  = _join(MAPS_DIR, "{0}", "worldcover", "ESA_WorldCover_10m_2020_v100_{0}.tif")
CCI = _join(MAPS_DIR, "{0}", "cci", "{0}_CCI.tif")
SSL = _join(MAPS_DIR, "{0}", "ssl4eo", "{0}.tif")
GEDI_CSV = _join(MAPS_DIR, "{0}", "gedi", "gedi_{0}.csv")
NODATA = -9999.0
WATER_CLASS = 80
EPOCH = np.datetime64("2019-04-17")
DAY0 = int((np.datetime64("2020-01-01") - EPOCH).astype(int))
DAY1 = int((np.datetime64("2020-12-31") - EPOCH).astype(int))

# The three original tiles (59GPM, 32TPT, 49SBT) are paired on all four maps of MODELS; the tiles added on
# 2026-10-05 (10TDL, 21NZD, 37LCL) have no SSL4EO map and are paired on ("aef", "agbd", "cci").

# Per-tile display crop (must match make_map_figure.py TILES "crop"), so the RMSEs are scored over
# exactly the pixels the map panel shows. None = whole AEF window.
CROP = {
    "59GPM": (637460.0, 5137000.0, 666170.0, 5165710.0),
    "32TPT": None,
    "49SBT": (234297.1, 3724522.1, 275379.7, 3765694.6),
    "10TDL": (434660.0, 4524870.0, 474950.0, 4565290.0),
    "21NZD": (834890.0, 327900.0, 874830.0, 365080.0),
    "37LCL": (334830.0, 9025030.0, 374960.0, 9065180.0),
}
MODELS = [("aef", "AEF"), ("agbd", "AGBD features"),
          ("ssl4eo", "SSL4EO-MoCo (30 m)"), ("cci", "ESA CCI v6.0")]


def sample1(path, xy) :
    with rasterio.open(path) as src :
        return np.array([v[0] for v in src.sample(xy, indexes=[1])], dtype="float64")


def paired_samples(tile, models = None, crop = None) :
    """Return (cx, cy, ref, {model_key: pred}) over the display-window, water-masked,
    all-models-valid GEDI cells -- i.e. exactly the reference set every panel's RMSE is computed on.

    The coordinates are returned as well as the values because make_map_figure.py draws these same
    cells as its GEDI row: the map row and the numbers on the map MUST come from one selection, or
    the figure would show a different footprint set than it scores.

    Args:
    - tile (str): MGRS tile name.
    - models (iterable or None): the map keys a cell must be valid in to count. None = all four
      (MODELS), which is how the 59GPM/32TPT/49SBT numbers were computed. Tiles with no SSL4EO map
      pass ("aef", "agbd", "cci"); the pairing set changes n, so it must match the published one.

    Returns:
    - np.ndarray, np.ndarray: cell-centre x, y in the tile's UTM CRS.
    - np.ndarray: the GEDI L4A reference value per cell (t/ha).
    - dict: model key -> that model's prediction at the same cells.
    """
    b = json.load(open(_join(MAPS_DIR, "bboxes.json")))[tile]
    b["aef_path"], b["agbd_path"] = _join(MAPS_DIR, b["aef_path"]), _join(MAPS_DIR, b["agbd_path"])
    crs = b["crs"]
    # `crop` overrides CROP[tile]: used to score a candidate display crop before it is written into
    # CROP / make_map_figure.TILES.
    win = crop if crop is not None else (CROP.get(tile) if CROP.get(tile) is not None else b["aef_utm"])   # display scope, matches the map
    paths = {"aef": b["aef_path"], "agbd": b["agbd_path"],
             "ssl4eo": SSL.format(tile), "cci": CCI.format(tile)}
    keys = [k for k, _ in MODELS] if models is None else list(models)
    unknown = set(keys) - set(paths)
    assert not unknown, f"{tile}: unknown model key(s) {sorted(unknown)}"
    paths = {k: paths[k] for k in keys}

    df = pd.read_csv(GEDI_CSV.format(tile))
    df = df[(df.date >= DAY0) & (df.date <= DAY1)]

    # The 10 m S2 cell grid comes from the AGBD-features raster whether or not "agbd" is paired.
    with rasterio.open(b["agbd_path"]) as g :
        gt, gh, gw = g.transform, g.height, g.width
    xs, ys = warp_transform("EPSG:4326", crs, df.lon.values, df.lat.values)
    xs, ys = np.asarray(xs), np.asarray(ys)

    # one median GEDI value per 10 m S2 cell (the AGBD grid), at the cell centre
    col = np.floor((xs - gt.c) / gt.a).astype(np.int64)
    row = np.floor((ys - gt.f) / gt.e).astype(np.int64)
    inside = (col >= 0) & (col < gw) & (row >= 0) & (row < gh)
    grp = pd.DataFrame({"row": row[inside], "col": col[inside],
                        "v": df.agbd.values.astype("float64")[inside]}
                       ).groupby(["row", "col"])["v"].median().reset_index()
    cx = gt.c + (grp["col"].values + 0.5) * gt.a
    cy = gt.f + (grp["row"].values + 0.5) * gt.e
    ref = grp["v"].values.astype("float64")
    xy = list(zip(cx, cy))

    pred = {k: sample1(p, xy) for k, p in paths.items()}
    water = sample1(WC.format(tile), xy) == WATER_CLASS
    in_win = (cx >= win[0]) & (cx <= win[2]) & (cy >= win[1]) & (cy <= win[3])
    ok = {k: (pred[k] != NODATA) & np.isfinite(pred[k]) for k in pred}
    keep = in_win & (~water) & np.isfinite(ref)
    for k in ok : keep &= ok[k]
    return cx[keep], cy[keep], ref[keep], {k: pred[k][keep] for k in pred}
