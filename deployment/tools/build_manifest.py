"""Select AEF files for a (pilot or production) inference run and split them into job chunks.

  python -u global/build_manifest.py --year 2020 --bbox 6 45 12 48 --bbox -64 -12 -58 -6 \\
         --max_files 40 --chunk 10 --out manifest/pilot2020

Source: the official AEF index (Source Cooperative, aef_index.parquet; 302,466 files 2017-2025).
Files are kept if they intersect any --bbox (lon_min lat_min lon_max lat_max; none = global) and
their centre lies within +-lat_max. They are sorted spatially -- zone, then north to south, then
west to east -- so a chunk is a contiguous block of neighbouring files (one zone per chunk), and
split into chunks of --chunk files. Writes <out>/manifest.csv (all selected files) and
<out>/chunk_0001.txt ... (one S3 path per line, 1-based to match SLURM array ids).

deployment/: also writes <out>/neighbours.json, {file stem: {"dr,dc": S3 path}} with each selected file's
up to 8 adjacent files of the same year and UTM zone, looked up in the FULL index (not only the selected
files), for inference_aef.py --neighbours. dr = -1 north / +1 south, dc = -1 west / +1 east. A zone's
files share one grid of 81,920 m files, so the neighbour is the file whose origin is one file size away;
the file size is asserted, and inference re-checks every neighbour's transform before using it.
"""
import argparse
from pathlib import Path

import pandas as pd

INDEX = "/scratch3/gsialelli/AEF/index_2026-03/aef_index.parquet"   # official AEF index (Source Cooperative), local copy on pf-pc28


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=INDEX)
    ap.add_argument("--year", type=int, nargs="+", required=True)
    ap.add_argument("--bbox", type=float, nargs=4, action="append", default=None,
                    metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"))
    ap.add_argument("--lat_max", type=float, default=75.0)
    ap.add_argument("--max_files", type=int, default=None, help="per bbox (pilot); none = all")
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = pd.read_parquet(a.index, columns=["path", "year", "utm_zone", "crs", "utm_west", "utm_south", "utm_east",
                                          "utm_north", "wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"])
    d = d[d.year.isin(a.year)]
    full = d.copy()                                     # all files of these years, for the neighbour lookup
    d = d[((d.wgs84_south + d.wgs84_north) / 2).abs() <= a.lat_max]
    assert len(d) > 0, "no files for these years / latitudes"
    sort = ["year", "utm_zone", "utm_north", "utm_west"]
    asc = [True, True, False, True]                     # north to south, west to east
    if a.bbox:
        parts = []
        for lo0, la0, lo1, la1 in a.bbox:
            m = (d.wgs84_east > lo0) & (d.wgs84_west < lo1) & (d.wgs84_north > la0) & (d.wgs84_south < la1)
            s = d[m].sort_values(sort, ascending=asc)
            assert len(s) > 0, f"bbox {lo0, la0, lo1, la1} intersects no AEF file"
            if a.max_files: s = s.head(a.max_files)
            print(f"bbox ({lo0}, {la0}, {lo1}, {la1}): {m.sum()} files, keeping {len(s)} "
                  f"(zones {sorted(s.utm_zone.unique())})")
            parts.append(s)
        d = pd.concat(parts).drop_duplicates("path")
    else:
        d = d.sort_values(sort, ascending=asc)

    # chunks never mix zones (a chunk = neighbouring files sharing one CRS and grid)
    chunks = []
    for _, g in d.groupby(["year", "utm_zone"], sort=False):
        paths = g.path.tolist()
        chunks += [paths[i:i + a.chunk] for i in range(0, len(paths), a.chunk)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "manifest.csv", index=False)
    for i, c in enumerate(chunks, start=1):
        (out / f"chunk_{i:04d}.txt").write_text("\n".join(c) + "\n")
    print(f"{len(d)} files in {len(chunks)} chunks -> {out}  (submit with --array=1-{len(chunks)})")

    # neighbours (same year, same zone, one file size away), from the full index
    import json, os
    size = (full.utm_east - full.utm_west)
    assert (size == size.iloc[0]).all() and ((full.utm_north - full.utm_south) == size.iloc[0]).all(), "AEF files are not all the same square size"
    S = float(size.iloc[0])
    key = lambda y, z, w, s: (int(y), z, round(w), round(s))
    by_key = {key(y, z, w, s): p for y, z, w, s, p in zip(full.year, full.utm_zone, full.utm_west, full.utm_south, full.path)}
    assert len(by_key) == len(full), "two AEF files share a grid position"
    nbs, n_in_sel, sel = {}, 0, set(d.path)
    for y, z, w, s, p in zip(d.year, d.utm_zone, d.utm_west, d.utm_south, d.path):
        stem = os.path.splitext(os.path.basename(p))[0]
        assert stem not in nbs, f"duplicate file stem {stem} (several years in one manifest?)"
        nbs[stem] = {}
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr, dc) == (0, 0): continue
                q = by_key.get(key(y, z, w + dc * S, s - dr * S))         # north (dr = -1) = larger y
                if q is not None:
                    nbs[stem][f"{dr},{dc}"] = q; n_in_sel += q in sel
    (out / "neighbours.json").write_text(json.dumps(nbs, indent=1, sort_keys=True))
    n = sum(len(v) for v in nbs.values())
    print(f"neighbours: {n} of {8 * len(nbs)} slots filled ({n_in_sel} by selected files, {n - n_in_sel} by files outside the selection) -> {out / 'neighbours.json'}")


if __name__ == "__main__":
    main()
