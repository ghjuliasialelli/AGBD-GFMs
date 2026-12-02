"""Compare two sets of AGB predictions file by file (e.g. fp16+compile vs tf32, or vs strict fp32).

  python -u global/compare_preds.py <ref_dir> <test_dir> [--tol 1.0]

Matches files by name (searched recursively). Reads scale/nodata from each file (uint16 x0.1 or
float32). Per file, on pixels valid in both: max, mean and p99.9 of |test - ref| (Mg/ha) and the share
of pixels differing by more than --tol; plus pixels that are nodata in one but not the other.
Exits non-zero if any file has nodata mismatches or NaN, so it can gate a precision switch.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


def load(p):
    with rasterio.open(p) as s:
        a = s.read(1).astype(np.float64)
        nod, sc = s.nodata, (s.scales[0] if s.dtypes[0] == "uint16" else 1.0)
    bad = ~np.isfinite(a) | (a == nod)
    return np.where(bad, np.nan, a * sc), bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("test")
    ap.add_argument("--tol", type=float, default=1.0)
    a = ap.parse_args()
    ref = {p.name: p for p in Path(a.ref).rglob("*.tif")}
    test = {p.name: p for p in Path(a.test).rglob("*.tif")}
    common = sorted(set(ref) & set(test))
    assert common, "no common files"
    rows = []
    for n in common:
        r, rb = load(ref[n]); t, tb = load(test[n])
        both = ~rb & ~tb
        d = np.abs(t - r)[both]
        rows.append(dict(file=n, valid_px=int(both.sum()), agb_mean=float(np.nanmean(r)) if both.any() else np.nan,
                         max_diff=float(d.max()) if d.size else 0.0, mean_diff=float(d.mean()) if d.size else 0.0,
                         p999_diff=float(np.percentile(d, 99.9)) if d.size else 0.0,
                         frac_gt_tol=float((d > a.tol).mean()) if d.size else 0.0,
                         nodata_mismatch=int((rb != tb).sum())))
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(t.round(4).to_string(index=False))
    allpx = t.valid_px.sum()
    print(f"\nCOMPARE {len(t)} files, {allpx:,} px: max |diff| {t.max_diff.max():.3f} Mg/ha, "
          f"pixel-weighted mean |diff| {(t.mean_diff * t.valid_px).sum() / allpx:.4f}, worst p99.9 {t.p999_diff.max():.3f}, "
          f"share > {a.tol:g} Mg/ha {(t.frac_gt_tol * t.valid_px).sum() / allpx:.2e}, nodata mismatches {t.nodata_mismatch.sum()}")
    if len(set(ref) ^ set(test)): print("only in one set:", sorted(set(ref) ^ set(test))[:10])
    sys.exit(1 if t.nodata_mismatch.sum() else 0)


if __name__ == "__main__":
    main()
