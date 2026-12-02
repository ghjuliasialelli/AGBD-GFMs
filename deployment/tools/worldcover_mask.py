"""Mask AGB prediction GeoTIFFs with ESA WorldCover 2020 (v100): water, snow/ice -> nodata.

  python -u deployment/tools/worldcover_mask.py <pred_dir> <out_dir> --wc_dir <WorldCover cache dir> \\
         [--classes 80 70] [--mask_wc_nodata true]

For every <pred_dir>/*.tif (one per AEF file, in its own UTM grid; uint16 + nodata 65535 or float32),
WorldCover is resampled onto the prediction's exact grid (rasterio reproject, nearest, exact transform: WorldCover is
categorical) and every band is set to nodata where WorldCover is one of --classes (default
80 = permanent water bodies, which includes the sea, and 70 = snow and ice) or, with
--mask_wc_nodata, where WorldCover has no data (value 0, or no WorldCover tile at all: ESA only
publishes the 3x3 degree tiles that contain land, so a missing tile means open sea). The prediction's
own nodata (AEF nodata, from inference --masking true) is kept.

WorldCover tiles are named after their lower-left corner (S42E171 covers lon 171-174, lat -42..-39;
checked on the local tile). Missing tiles are downloaded once into --wc_dir from the public bucket
s3://esa-worldcover/v100/2020/map/ (unsigned; on Euler compute nodes, module load eth_proxy first),
written atomically. Use --no_download to refuse downloads (all tiles must be cached).

Writes <out_dir>/<name>.tif (same profile, band descriptions, scales and transform as the input;
written to .<name>.tif.part, then renamed) and <out_dir>/worldcover_mask.csv: per file, pixels valid
before, masked per reason, valid after, WorldCover tiles used and tiles absent. Exits non-zero on any
failure, so it can gate the mosaic.
"""
import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds, reproject, Resampling

BUCKET, PREFIX = "esa-worldcover", "v100/2020/map"
WC_NODATA = 0


def str2bool(v):
    return str(v).lower() in ("true", "t", "yes", "1")


def tile_name(lat0, lon0):
    """WorldCover tile whose lower-left corner is (lat0, lon0), both multiples of 3."""
    return f"ESA_WorldCover_10m_2020_v100_{'N' if lat0 >= 0 else 'S'}{abs(lat0):02d}{'E' if lon0 >= 0 else 'W'}{abs(lon0):03d}_Map.tif"


def tiles_for_bounds(west, south, east, north):
    """Names of the 3x3 degree WorldCover tiles intersecting a lon/lat box (no antimeridian crossing)."""
    assert west < east and south < north, (west, south, east, north)
    lats = range(int(math.floor(south / 3)) * 3, int(math.ceil(north / 3)) * 3, 3)
    lons = range(int(math.floor(west / 3)) * 3, int(math.ceil(east / 3)) * 3, 3)
    return [tile_name(la, lo) for la in lats for lo in lons]


class TileCache:
    """Local WorldCover tiles, downloaded on first use. Remembers which tiles do not exist (no land)."""

    def __init__(self, wc_dir, download):
        self.dir, self.download, self.absent, self._s3 = Path(wc_dir), download, set(), None
        self.dir.mkdir(parents=True, exist_ok=True)

    def s3(self):
        if self._s3 is None:
            import boto3
            from botocore import UNSIGNED
            from botocore.config import Config
            self._s3 = boto3.client("s3", region_name="eu-central-1",
                                    config=Config(signature_version=UNSIGNED, retries={"max_attempts": 10, "mode": "adaptive"}))
        return self._s3

    def get(self, name):
        """Local path of the tile, or None if ESA publishes no such tile."""
        p = self.dir / name
        if p.exists(): return p
        if name in self.absent or (self.dir / f"{name}.absent").exists(): return None
        if not self.download: raise FileNotFoundError(f"{p} not cached and --no_download given")
        from botocore.exceptions import ClientError
        key = f"{PREFIX}/{name}"
        try:
            size = self.s3().head_object(Bucket=BUCKET, Key=key)["ContentLength"]
        except ClientError as e:
            if e.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                self.absent.add(name); (self.dir / f"{name}.absent").touch(); return None
            raise
        part = p.with_name(p.name + f".{os.getpid()}.part")
        self.s3().download_file(BUCKET, key, str(part))
        assert part.stat().st_size == size, (name, part.stat().st_size, size)
        os.replace(part, p)
        print(f"downloaded {name} ({size / 1e6:.0f} MB)", flush=True)
        return p


def worldcover_on_grid(crs, transform, height, width, tiles):
    """WorldCover classes on a target grid (nearest), WC_NODATA where no tile covers a pixel."""
    out = np.full((height, width), WC_NODATA, dtype=np.uint8)
    for t in tiles:
        a = np.full((height, width), WC_NODATA, dtype=np.uint8)
        with rasterio.open(t) as src:
            assert src.dtypes[0] == "uint8" and src.crs.to_epsg() == 4326, (t, src.dtypes, src.crs)
            # tolerance = 0: exact per-pixel transform. GDAL's default 0.125 px approximation flipped
            # 7 of 20,000 sampled pixels at class boundaries vs an independent centre lookup.
            reproject(rasterio.band(src, 1), a, src_nodata=WC_NODATA, dst_nodata=WC_NODATA, dst_crs=crs,
                      dst_transform=transform, resampling=Resampling.nearest, tolerance=0)
        out = np.where(a != WC_NODATA, a, out)       # tiles do not overlap; this fills each tile's part
    return out


def mask_file(f, out_dir, cache, classes, mask_wc_nodata):
    with rasterio.open(f) as src:
        profile, data = src.profile, src.read()
        nod, descs, scales, offsets, tags = src.nodata, src.descriptions, src.scales, src.offsets, src.tags()
        crs, transform, h, w = src.crs, src.transform, src.height, src.width
        west, south, east, north = transform_bounds(crs, "EPSG:4326", *src.bounds, densify_pts=21)
    assert nod is not None, f"{f}: no nodata value"
    assert transform.e < 0, f"{f}: not north-up ({transform})"
    names = tiles_for_bounds(west, south, east, north)
    paths = {n: cache.get(n) for n in names}
    present = [p for p in paths.values() if p is not None]
    wc = worldcover_on_grid(crs, transform, h, w, present)

    invalid = np.zeros((h, w), bool)
    for b in data: invalid |= (b == nod) if not np.isnan(nod) else np.isnan(b)
    reasons = {f"wc{c}": np.isin(wc, [c]) for c in classes}
    if mask_wc_nodata: reasons["wc_nodata"] = wc == WC_NODATA
    mask = np.zeros((h, w), bool)
    for m in reasons.values(): mask |= m
    row = dict(file=f.name, px=h * w, valid_before=int((~invalid).sum()))
    for k, m in reasons.items(): row[f"masked_{k}"] = int((m & ~invalid).sum())    # predictions removed, per reason (may overlap)
    data[:, mask] = nod
    row["valid_after"] = int((~(invalid | mask)).sum())
    row["tiles_used"] = " ".join(sorted(p.name for p in present))
    row["tiles_absent"] = " ".join(sorted(n for n, p in paths.items() if p is None))

    out = Path(out_dir) / f.name
    part = out.with_name(f".{f.name}.part")
    tags.update(WORLDCOVER_MASK=f"ESA WorldCover 2020 v100, nearest; nodata where class in {list(classes)}"
                                + (" or WorldCover has no data" if mask_wc_nodata else ""))
    with rasterio.open(part, "w", **{**profile, "driver": "GTiff"}) as dst:
        dst.write(data)
        dst.update_tags(**tags)
        for i, d in enumerate(descs, start=1):
            if d: dst.set_band_description(i, d)
        dst.scales, dst.offsets = scales, offsets
    os.replace(part, out)

    # what was written must be what was meant
    with rasterio.open(out) as o:
        assert o.crs == crs and o.transform == transform and (o.height, o.width) == (h, w), f"{out}: grid changed"
        assert tuple(o.scales) == tuple(scales), f"{out}: scales {o.scales} != {scales}"
        assert np.array_equal(o.read(1) == nod, invalid | mask), f"{out}: nodata mask not as computed"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--wc_dir", required=True, help="local WorldCover tile cache (downloaded into on demand)")
    ap.add_argument("--classes", type=int, nargs="+", default=[80, 70], help="WorldCover classes set to nodata (80 water, 70 snow/ice)")
    ap.add_argument("--mask_wc_nodata", type=str2bool, default="true", help="also mask where WorldCover has no data / no tile (open sea)")
    ap.add_argument("--no_download", action="store_true")
    a = ap.parse_args()
    files = sorted(Path(a.pred_dir).glob("*.tif"))
    assert files, f"no .tif in {a.pred_dir}"
    out_dir = Path(a.out_dir)
    assert out_dir.resolve() != Path(a.pred_dir).resolve(), "out_dir must differ from pred_dir (inputs are kept)"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = TileCache(a.wc_dir, download=not a.no_download)
    rows, failed = [], []
    for f in files:
        try:
            r = mask_file(f, out_dir, cache, a.classes, a.mask_wc_nodata)
            rows.append(r)
            print(f"{f.name}: valid {r['valid_before']} -> {r['valid_after']} px "
                  + " ".join(f"{k}={v}" for k, v in r.items() if k.startswith("masked_")), flush=True)
        except Exception as e:
            failed.append((f.name, repr(e)[:300])); print(f"FAILED {f.name}: {e!r}", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(out_dir / "worldcover_mask.csv", index=False)
    if len(t):
        tot = t.drop(columns=["file", "tiles_used", "tiles_absent"]).sum()
        print("TOTAL " + " ".join(f"{k}={int(v)}" for k, v in tot.items()))
    print(f"WORLDCOVER_MASK {len(rows)}/{len(files)} OK")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
