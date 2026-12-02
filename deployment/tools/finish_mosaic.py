"""Finish and check the NZ mosaic written by gdalwarp (deployment/runs/nz_postprocess.sh).

  python -u deployment/tools/finish_mosaic.py <mosaic.tif> --like <one per-file prediction> \\
         [--crs EPSG:2193] [--res 10] [--area_tol 0.01] [--inputs <dir of the warped files>]

- Copies the band descriptions, scales/offsets and tags of --like onto the mosaic (gdalwarp does not
  reliably carry them), and tags the mosaic's provenance.
- Checks: CRS, resolution, north-up, uint16 with nodata 65535, band count equal to --like, every band
  with the same nodata pixels.
- Area check: the valid area of the mosaic (px x res^2) against the summed valid area of the inputs
  (--inputs, default the directory of --like). Both are areas in their own projection: the UTM and NZTM
  scale factors differ by < 0.1% over New Zealand, and bilinear resampling only moves the nodata edge by
  up to a pixel, so a larger gap means files were dropped or duplicated. Exits non-zero beyond --area_tol.
Reads the mosaic in strips (it is ~10^10 px), never whole.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window


def valid_px(path, strip = 4096):
    """Pixels where band 1 is not nodata, and whether every band shares band 1's nodata pixels."""
    n, same = 0, True
    with rasterio.open(path) as src:
        nod = src.nodata
        for r0 in range(0, src.height, strip):
            w = Window(0, r0, src.width, min(strip, src.height - r0))
            a = src.read(window = w)
            inv = a[0] == nod
            n += int((~inv).sum())
            same &= all(np.array_equal(b == nod, inv) for b in a[1:])
    return n, same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mosaic")
    ap.add_argument("--like", required = True)
    ap.add_argument("--inputs", default = None)
    ap.add_argument("--crs", default = "EPSG:2193")
    ap.add_argument("--res", type = float, default = 10.0)
    ap.add_argument("--area_tol", type = float, default = 0.01)
    a = ap.parse_args()
    fails = []

    with rasterio.open(a.like) as like:
        descs, scales, offsets, tags, count = like.descriptions, like.scales, like.offsets, like.tags(), like.count
    with rasterio.open(a.mosaic, "r+") as m:
        if m.count != count: fails.append(f"band count {m.count} != {count}")
        for i, d in enumerate(descs, start = 1):
            if d and i <= m.count: m.set_band_description(i, d)
        m.scales, m.offsets = scales[:m.count], offsets[:m.count]
        m.update_tags(**tags, MOSAIC=f"gdalwarp of the WorldCover-masked per-file UTM predictions to {a.crs}, "
                                     f"{a.res:g} m, bilinear, nodata excluded")
    with rasterio.open(a.mosaic) as m:
        t = m.transform
        if m.crs != rasterio.crs.CRS.from_string(a.crs): fails.append(f"crs {m.crs} != {a.crs}")
        if (abs(t.a), abs(t.e)) != (a.res, a.res): fails.append(f"res {t.a}, {t.e}")
        if t.e >= 0: fails.append(f"not north-up (e = {t.e})")
        if m.dtypes[0] != "uint16" or m.nodata != 65535: fails.append(f"dtype {m.dtypes[0]} nodata {m.nodata}")
        if tuple(m.scales) != tuple(scales[:m.count]): fails.append(f"scales {m.scales}")
        print(f"mosaic {m.width} x {m.height} px, {m.crs}, scales {m.scales}, bands {m.descriptions}")

    n_mosaic, same = valid_px(a.mosaic)
    if not same: fails.append("bands do not share the nodata mask")
    inputs = sorted(Path(a.inputs or Path(a.like).parent).glob("*.tif"))
    area_in = 0.0
    for f in inputs:
        n, _ = valid_px(f)
        with rasterio.open(f) as src: area_in += n * abs(src.transform.a * src.transform.e)
    area_m = n_mosaic * a.res * a.res
    ratio = area_m / area_in if area_in else float("nan")
    print(f"AREA inputs={len(inputs)} files {area_in / 1e6:.1f} km2 valid; mosaic {area_m / 1e6:.1f} km2 valid; ratio {ratio:.5f}")
    if not abs(ratio - 1) <= a.area_tol: fails.append(f"valid area ratio {ratio:.5f} outside 1 +- {a.area_tol}")

    print("FINISH_MOSAIC " + ("OK" if not fails else "FAIL: " + "; ".join(fails)))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
