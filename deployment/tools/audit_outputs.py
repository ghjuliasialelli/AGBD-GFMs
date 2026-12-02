"""Audit AGB prediction GeoTIFFs; exit non-zero if any fails (gate for the pipeline).

  python -u global/audit_outputs.py <pred_dir> [--sources <dir with the AEF inputs>] [--max_agb 1500]

Per file: --size x --size px (default 8192, one AEF file), 10 m, UTM CRS (EPSG 326xx/327xx), north-up, uint16 with nodata 65535 and
scale 0.1 (or float32), plausible values (no AGB above --max_agb Mg/ha; flags NaN), and the
nodata fraction. With --sources (the AEF files, matched by name): same CRS, the transform equals
the source's (north-up version of it if the source is south-up), and nodata exactly where the AEF
input is nodata (run inference with --masking true). Every band (AGB, STD) must have the same nodata
pixels as band 1. Writes <pred_dir>/audit.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from affine import Affine


def north_up(t, h):
    return Affine(t.a, t.b, t.c, t.d, -t.e, t.f + t.e * h) if t.e > 0 else t


def audit(f, src_dir, max_agb, size = 8192):
    fails = []
    with rasterio.open(f) as o:
        a, t, crs, nod, dt = o.read(1), o.transform, o.crs, o.nodata, o.dtypes[0]
        others = [o.read(i) for i in range(2, o.count + 1)]
        scale = o.scales[0] if dt == "uint16" else 1.0
        if (o.width, o.height) != (size, size): fails.append(f"size {o.width}x{o.height}")
        if (abs(t.a), abs(t.e)) != (10.0, 10.0): fails.append(f"res {t.a},{t.e}")
    epsg = crs.to_epsg() if crs else None
    if not epsg or not (32601 <= epsg <= 32660 or 32701 <= epsg <= 32760): fails.append(f"crs {crs}")
    if t.e >= 0: fails.append(f"not north-up (e={t.e})")
    if dt == "uint16":
        if nod != 65535: fails.append(f"nodata {nod}")
        if abs(scale - 0.1) > 1e-9: fails.append(f"scale {scale}")
        invalid = a == nod
    else:
        invalid = ~np.isfinite(a) | (a == nod)
    for i, b in enumerate(others, start = 2):
        b_invalid = (b == nod) if dt == "uint16" else (~np.isfinite(b) | (b == nod))
        if not np.array_equal(b_invalid, invalid): fails.append(f"band {i} nodata differs from band 1 ({int((b_invalid != invalid).sum())} px)")
    v = a[~invalid].astype(np.float64) * scale
    nodata_frac = float(invalid.mean())
    if dt != "uint16" and np.isnan(a).any() and nod is not None and not np.isnan(nod): fails.append("NaN in data")
    if v.size and v.max() > max_agb: fails.append(f"max AGB {v.max():.1f} > {max_agb}")
    row = dict(file=f.name, nodata_frac=round(nodata_frac, 4), agb_p50=float(np.median(v)) if v.size else np.nan,
               agb_p99=float(np.percentile(v, 99)) if v.size else np.nan, agb_max=float(v.max()) if v.size else np.nan)
    if src_dir:
        s = Path(src_dir) / (f.stem + ".tiff")
        if not s.exists(): fails.append(f"source missing {s.name}")
        else:
            with rasterio.open(s) as src:
                valid = src.read(1) != -128
                if src.transform.e > 0: valid = valid[::-1]
                if src.crs != crs: fails.append(f"crs {crs} != source {src.crs}")
                if north_up(src.transform, src.height) != t: fails.append("transform != source (north-up)")
            if not np.array_equal(invalid, ~valid):
                fails.append(f"nodata mismatch: {int((invalid & valid).sum())} valid px without prediction, "
                             f"{int((~invalid & ~valid).sum())} predictions on AEF nodata")
    row["status"] = "OK" if not fails else "FAIL: " + "; ".join(fails)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_dir")
    ap.add_argument("--sources", default=None)
    ap.add_argument("--max_agb", type=float, default=1500.0)
    ap.add_argument("--size", type=int, default=8192, help="expected width = height (px)")
    a = ap.parse_args()
    files = sorted(Path(a.pred_dir).rglob("*.tif"))
    assert files, f"no .tif under {a.pred_dir}"
    t = pd.DataFrame([audit(f, a.sources, a.max_agb, a.size) for f in files])
    t.to_csv(Path(a.pred_dir) / "audit.csv", index=False)
    bad = t[t.status != "OK"]
    print(t.to_string(index=False))
    print(f"AUDIT {len(t) - len(bad)}/{len(t)} OK")
    sys.exit(1 if len(bad) else 0)


if __name__ == "__main__":
    main()
