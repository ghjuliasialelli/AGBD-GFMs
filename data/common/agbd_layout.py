"""

Helpers shared by the embedding builders that follow the full-AGBD sample layout
(data/tessera/download_full.py and data/tessera/audit_full.py):

- full_layout / full_gedi / layout_from_h5: the flat order of the full-AGBD samples of a split and year
  (files 0..19, tiles sorted, rows in order), as initialize_index() in model/dataset.py reads them, and
  the /tiles table that records it in a built file.
- lonlat_from_gedi: decode the GEDI coordinates (lat_decimal is SIGNED, lat_offset unsigned).
- alignment_check: an embedding -> Sentinel-2 NDVI linear fit, scored under flips, a transpose and 1-2 px
  shifts of the embedding patch. The stored orientation must score best.

"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# AGBD stores 12 S2 bands B01 B02 B03 B04 B05 B06 B07 B08 B8A B09 B11 B12.
S2_B04, S2_B08 = 3, 7

def lonlat_from_gedi(lat_dec, lat_off, lon_dec, lon_off) -> tuple[np.ndarray, np.ndarray]:
    """lat_decimal is SIGNED, lat_offset unsigned: value = sign(dec) * (|dec| + off)."""
    lat_dec, lon_dec = np.asarray(lat_dec, np.float64), np.asarray(lon_dec, np.float64)
    lats = np.sign(lat_dec) * (np.abs(lat_dec) + np.asarray(lat_off, np.float64))
    lons = np.sign(lon_dec) * (np.abs(lon_dec) + np.asarray(lon_off, np.float64))
    return lons, lats


FULL_FNAME = "data_subset-{year}-v{version}_{i}-20.h5"  # the full AGBD, as model/dataset.py reads it


GEDI_KEYS = ("lat_decimal", "lat_offset", "lon_decimal", "lon_offset")


def full_layout(agbd_dir: Path, year: int, split: str, mapping: Path, version: int = 4) -> list[dict]:
    """Flat order of the full-AGBD samples of `split` for `year`: files i = 0..19, tiles sorted within
    a file, rows 0..n-1 within a tile. Tile membership comes from biomes_splits_to_name.pkl, exactly
    as initialize_index() in model/dataset.py. Returns [{file, tile, start, count}]."""
    import pickle
    import h5py
    with open(mapping, "rb") as fh: split_tiles = set(pickle.load(fh)[split])
    layout, start, seen = [], 0, set()
    for i in range(20):
        fname = FULL_FNAME.format(year=year, version=version, i=i)
        with h5py.File(Path(agbd_dir) / fname, "r") as f:
            for tile in sorted(set(f.keys()) & split_tiles):
                assert tile not in seen, f"tile {tile} appears in more than one {year} file"
                seen.add(tile)
                count = int(f[tile]["GEDI"]["lat_decimal"].shape[0])
                layout.append({"file": fname, "tile": tile, "start": start, "count": count})
                start += count
    assert start > 0, f"no {split} samples for {year} in {agbd_dir}"
    return layout


def full_gedi(agbd_dir: Path, layout: list[dict]) -> dict[str, np.ndarray]:
    """The GEDI coordinate arrays of a full_layout(), concatenated in its flat order."""
    import h5py
    out = {k: [] for k in GEDI_KEYS}
    for t in layout:
        with h5py.File(Path(agbd_dir) / t["file"], "r") as f:
            for k in GEDI_KEYS: out[k].append(f[t["tile"]]["GEDI"][k][:])
    return {k: np.concatenate(v) for k, v in out.items()}


def layout_from_h5(fo) -> list[dict]:
    """Read back the /tiles table that download.py --full writes."""
    t = fo["tiles"]
    return [{"file": f.decode(), "tile": n.decode(), "start": int(s), "count": int(c)}
            for f, n, s, c in zip(t["file"][:], t["name"][:], t["start"][:], t["count"][:])]


def _r2(X: np.ndarray, y: np.ndarray, coef: np.ndarray) -> float:
    pred = X @ coef
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


def alignment_check(feats: np.ndarray, s2: np.ndarray, rng: np.random.Generator) -> dict[str, float]:
    """R^2 of an embedding -> NDVI linear map, fitted on the stored orientation of half the samples
    and scored on the other half under several geometric transforms of the embedding patch."""
    red, nir = s2[..., S2_B04].astype(np.float32), s2[..., S2_B08].astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (nir - red) / (nir + red)
    n = len(feats)  # feats: dequantized embeddings, (n, 25, 25, 128)
    perm = rng.permutation(n)
    fit, ev = perm[: n // 2], perm[n // 2:]
    m = 4  # crop margin so shifted versions stay inside the patch

    def pairs(idx, tf):
        F = np.stack([tf(feats[i]) for i in idx])[:, m:-m, m:-m].reshape(-1, feats.shape[-1])
        y = ndvi[idx][:, m:-m, m:-m].reshape(-1)
        ok = np.isfinite(F).all(1) & np.isfinite(y)
        return np.c_[F[ok], np.ones(ok.sum())], y[ok]

    transforms = {
        "stored": lambda p: p,
        "flip_ud": lambda p: p[::-1],
        "flip_lr": lambda p: p[:, ::-1],
        "transpose": lambda p: p.transpose(1, 0, 2),
        "shift_r+1": lambda p: np.roll(p, 1, 0), "shift_r-1": lambda p: np.roll(p, -1, 0),
        "shift_c+1": lambda p: np.roll(p, 1, 1), "shift_c-1": lambda p: np.roll(p, -1, 1),
        "shift_r+2": lambda p: np.roll(p, 2, 0), "shift_c+2": lambda p: np.roll(p, 2, 1),
    }
    X, y = pairs(fit, transforms["stored"])
    assert len(y) > 1000, f"only {len(y)} valid pixels to fit the alignment check"
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return {name: _r2(*pairs(ev, tf), coef) for name, tf in transforms.items()}
