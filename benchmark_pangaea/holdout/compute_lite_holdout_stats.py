"""

AGBD-Lite inputs of the PANGAEA geographic generalization runs (TerraMind+SAR LoRA on full AGBD,
../trainfull_runs/lora_holdout/; their dataset configs come from make_full_holdout_configs.py).

Writes two things:

1. AGBD-Lite-continents.npz (into --out_dir, default <AGBD_LOCAL_H5>/AGBD-Lite)
   One int8 continent code per AGBD-Lite row, for train / val / test, plus `names` and `agbd_sha1_<split>` (sha1 of
   the split's GEDI/agbd column: the dataset refuses a file with another row order, e.g. AGBD-Lite-MT3-*). It is what
   pangaea/datasets/agbdlite.py reads to drop (train, val) or keep (test) a region; the full-AGBD runs use it to
   filter the AGBD-Lite validation set (checkpoint selection). The labels come from lite_rows_for_region below
   (mapping_lite_to_og.pkl + tiles_per_region.pkl, the region definition of model/dataset.py), and the continents
   are asserted to PARTITION every split.

2. AGBD-Lite-train-histograms.npz (into --out_dir): per-continent DN histograms of the train split, from which
   make_full_holdout_configs.py derives the SAR clip bounds of each region (--from_cache: reuse them).

The S2 / SAR statistics follow the recipe of configs/dataset/agbdlite.yaml:
   - optical: mean / std / min / max of the surface reflectance of valid pixels, exactly as
     data/agbd_lite/compute_statistics.py (sr = (DN - 1000*BOA_offset) / 10000, DN == 0 and sr <= 0 excluded).
   - sar: ALOS-PALSAR-2 gamma0 in dB (20 log10 DN - 83) of valid pixels (DN > 1). Clip bounds = p0.1 / p99.9,
     rounded OUTWARDS to whole dB (floor / ceil); mean / std on the clipped dB.
Before writing anything, the stats over ALL train rows must reproduce configs/dataset/agbdlite.yaml (exit 1
otherwise): that is the check that the recipe is the one the baseline was trained with.

All statistics are computed EXACTLY from integer histograms (S2: DN - 1000*offset; SAR: DN), per continent,
in one pass; "everything but R" is the sum of the other continents' histograms.

Run (local, CPU, ~15-30 min for the pass; the rest is instant):
    .venv/bin/python benchmark_pangaea/holdout/compute_lite_holdout_stats.py
    .venv/bin/python benchmark_pangaea/holdout/compute_lite_holdout_stats.py --from_cache   # re-derive only

env: .venv (imports model/dataset.py and the repo-root config.py)

"""

###################################################################################################
# Imports

import argparse
import hashlib
import os
import sys
from os.path import join, dirname, abspath, isfile

import pickle

import h5py
import numpy as np
import yaml

REPO = dirname(dirname(dirname(abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, join(REPO, 'model'))
from config import CFG, get_paths, is_local # repo-root config.py
from dataset import continent_to_region

CONTINENTS = list(continent_to_region) # code i <-> CONTINENTS[i], stored in the npz as `names`
HOLDOUT = ['SouthAsia', 'Africa', 'SouthAmerica'] # the regions of the geographic generalization runs
SPLITS = ['train', 'val', 'test']
S2_BANDS = ['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B09', 'B11', 'B12'] # agbdlite.py order
ALOS_BANDS = ['HH', 'HV'] # agbdlite.py order (yaml names them VV / VH)
K = 65536 # histogram length: S2 values DN - 1000*offset > 0 and SAR DN are both in [0, 65535]
BATCH = 8192
P_LO, P_HI = 0.001, 0.999

###################################################################################################
# Row -> continent

def lite_rows_for_region(mode, path_lite_mapping, path_mapping, hold_out_region, keep_region, n_rows) :
    """
    AGBD-Lite rows in (keep_region) or outside a region. An AGBD-Lite file is one flat list of samples with no tile
    structure, so this goes through the Lite -> original (tile, idx) mapping and uses the same region -> tiles
    definition as the full-AGBD geographic hold-outs (initialize_index in model/dataset.py).

    Args:
    - mode (str): train, val or test
    - path_lite_mapping (str): directory containing mapping_lite_to_og.pkl
    - path_mapping (str): directory containing tiles_per_region.pkl
    - hold_out_region (str): a key of `continent_to_region`, e.g. SouthAsia
    - keep_region (bool): keep only the region (True) or drop it (False)
    - n_rows (int): number of rows in the AGBD-Lite file, to check the mapping against

    Returns:
    - rows (np.ndarray): sorted AGBD-Lite row indices to keep
    """

    if hold_out_region not in continent_to_region :
        raise ValueError(f"Unknown hold_out_region {hold_out_region!r}; expected one of {list(continent_to_region)}")
    with open(join(path_lite_mapping, 'mapping_lite_to_og.pkl'), 'rb') as f :
        lite_to_og = pickle.load(f)[mode]
    assert len(lite_to_og) == n_rows, f"mapping_lite_to_og[{mode}] has {len(lite_to_og)} rows, AGBD-Lite-{mode}.h5 has {n_rows}"
    with open(join(path_mapping, 'tiles_per_region.pkl'), 'rb') as f :
        tiles_per_region = pickle.load(f)
    hold_out_tiles = set(str(t) for region in continent_to_region[hold_out_region] for t in tiles_per_region[region])
    in_region = np.fromiter((str(tile) in hold_out_tiles for tile, _ in lite_to_og), dtype = bool, count = n_rows)
    rows = np.flatnonzero(in_region if keep_region else ~in_region)
    assert len(rows) > 0, f"AGBD-Lite {mode}: no rows left after {'keeping' if keep_region else 'holding out'} {hold_out_region}"
    print(f"AGBD-Lite {mode}: {'keeping only' if keep_region else 'holding out'} {hold_out_region} "
          f"({int(in_region.sum()):,} of {n_rows:,} rows in region) -> {len(rows):,} rows used")
    return rows


def continent_labels(paths, split, n_rows) :
    """One int8 code per row of AGBD-Lite-<split>.h5, from model/dataset.py; asserts the continents partition it."""
    label = np.full(n_rows, -1, dtype = np.int8)
    for ci, c in enumerate(CONTINENTS) :
        rows = lite_rows_for_region(split, paths['aef_norm'], paths['map'], c, True, n_rows)
        assert np.all(label[rows] == -1), f'{split}: rows assigned to two continents ({c})'
        label[rows] = ci
    assert np.all(label >= 0), f'{split}: {np.sum(label < 0)} rows belong to no continent'
    return label

###################################################################################################
# Histogram pass

def histogram_pass(path_train, label) :
    """Per-continent integer histograms of the train split: s2[c, band, k] and sar[c, band, dn]."""
    n_c = len(CONTINENTS)
    s2 = np.zeros((n_c, len(S2_BANDS), K), dtype = np.int64)
    sar = np.zeros((n_c, len(ALOS_BANDS), K), dtype = np.int64)
    with h5py.File(path_train, 'r') as f :
        n = f['GEDI']['agbd'].shape[0]
        assert n == len(label)
        s2_order, alos_order = list(f['S2_bands'].attrs['order']), list(f['ALOS_bands'].attrs['order'])
        s2_idx, alos_idx = [s2_order.index(b) for b in S2_BANDS], [alos_order.index(b) for b in ALOS_BANDS]
        has_offset = 'S2_boa_offset' in f['Sentinel_metadata']
        for i in range(0, n, BATCH) :
            j = min(i + BATCH, n)
            lab = label[i:j].astype(np.int64)[:, None, None] # (b, 1, 1)
            dn_s2 = f['S2_bands'][i:j][..., s2_idx].astype(np.int64) # (b, 25, 25, 12)
            off = f['Sentinel_metadata']['S2_boa_offset'][i:j].astype(np.int64) if has_offset else np.zeros(j - i, dtype = np.int64)
            assert np.isin(off, [0, 1]).all(), f'unexpected S2_boa_offset values {np.unique(off)}'
            k = dn_s2 - 1000 * off[:, None, None, None]
            for bi in range(len(S2_BANDS)) :
                kb, db = k[..., bi], dn_s2[..., bi]
                valid = (db != 0) & (kb > 0) # == compute_statistics.py: nodata DN 0 and sr <= 0 are dropped
                idx = (np.broadcast_to(lab, kb.shape)[valid] * K + kb[valid])
                s2[:, bi, :] += np.bincount(idx, minlength = n_c * K).reshape(n_c, K)
            dn_sar = f['ALOS_bands'][i:j][..., alos_idx].astype(np.int64)
            for bi in range(len(ALOS_BANDS)) :
                db = dn_sar[..., bi]
                valid = db > 1 # DN 0 and 1 (= -83 dB) are nodata, as in agbd.py alos_dn_to_db
                idx = np.broadcast_to(lab, db.shape)[valid] * K + db[valid]
                sar[:, bi, :] += np.bincount(idx, minlength = n_c * K).reshape(n_c, K)
            if (i // BATCH) % 10 == 0 : print(f'  {j:>8,d} / {n:,d} rows', flush = True)
    return s2, sar

###################################################################################################
# Stats from histograms

def weighted_mean_std(values, counts) :
    w = counts.astype(np.float64)
    mean = np.sum(w * values) / w.sum()
    std = np.sqrt(np.sum(w * (values - mean) ** 2) / w.sum())
    return mean, std


def percentile(values, counts, q) :
    """Same convention as data/agbd_lite/compute_statistics.py get_percentiles: values[#(cdf < q)]."""
    cdf = np.cumsum(counts) / counts.sum()
    return values[np.sum(cdf < q)]


def stats_from_hist(s2, sar) :
    """s2: (12, K), sar: (2, K) histograms of one set of rows -> the four yaml stats per modality."""
    k = np.arange(K)
    out = {'data_mean': {'optical': [], 'sar': []}, 'data_std': {'optical': [], 'sar': []},
           'data_min': {'optical': [], 'sar': []}, 'data_max': {'optical': [], 'sar': []}, 'raw_sar_percentiles': []}
    for h in s2 :
        nz = np.flatnonzero(h)
        sr = k[nz].astype(np.float64) / 10000
        mean, std = weighted_mean_std(sr, h[nz])
        out['data_mean']['optical'].append(mean); out['data_std']['optical'].append(std)
        out['data_min']['optical'].append(k[nz[0]] / 10000); out['data_max']['optical'].append(k[nz[-1]] / 10000)
    for h in sar :
        nz = np.flatnonzero(h)
        db = 20 * np.log10(k[nz].astype(np.float64)) - 83.0
        p_lo, p_hi = percentile(db, h[nz], P_LO), percentile(db, h[nz], P_HI)
        lo, hi = float(np.floor(p_lo)), float(np.ceil(p_hi))
        mean, std = weighted_mean_std(np.clip(db, lo, hi), h[nz])
        out['data_mean']['sar'].append(mean); out['data_std']['sar'].append(std)
        out['data_min']['sar'].append(lo); out['data_max']['sar'].append(hi)
        out['raw_sar_percentiles'].append((p_lo, p_hi))
    return out


def check_against(new, ref, label) :
    """Compare to a yaml's stats. min/max exact (to float32), mean/std to 1e-4 relative. Returns ok."""
    ok = True
    for stat in ['data_mean', 'data_std', 'data_min', 'data_max'] :
        for mod in ['optical', 'sar'] :
            a, b = np.asarray(new[stat][mod], dtype = np.float64), np.asarray(ref[stat][mod], dtype = np.float64)
            if stat in ['data_min', 'data_max'] : good = np.allclose(np.float32(a), np.float32(b), rtol = 0, atol = 1e-6)
            else : good = np.allclose(a, b, rtol = 1e-4, atol = 0)
            if not good :
                ok = False
                print(f'  MISMATCH {label} {stat}.{mod}:\n    new {np.round(a, 7).tolist()}\n    ref {np.round(b, 7).tolist()}')
    return ok


def fmt(values) :
    return '[' + ', '.join(f'{float(np.float32(v)):.8g}' for v in values) + ']'


###################################################################################################
# Code execution

if __name__ == '__main__' :

    parser = argparse.ArgumentParser()
    parser.add_argument('--lite_dir', default = join(CFG['AGBD_LOCAL_H5'], 'AGBD-Lite'), help = 'AGBD-Lite-{train,val,test}.h5')
    parser.add_argument('--out_dir', default = join(CFG['AGBD_LOCAL_H5'], 'AGBD-Lite'), help = 'Where the two .npz files go.')
    parser.add_argument('--pangaea_dir', default = CFG['AGBD_PANGAEA_DIR'], help = 'Where configs/dataset/ lives.')
    parser.add_argument('--from_cache', action = 'store_true', help = 'Reuse AGBD-Lite-train-histograms.npz instead of reading the h5.')
    args = parser.parse_args()

    paths = get_paths(local = is_local())
    path_mapping = join(paths['aef_norm'], 'mapping_lite_to_og.pkl')
    with open(path_mapping, 'rb') as f : md5_mapping = hashlib.md5(f.read()).hexdigest()
    path_labels = join(args.out_dir, 'AGBD-Lite-continents.npz')
    path_hist = join(args.out_dir, 'AGBD-Lite-train-histograms.npz')

    # 1. Row -> continent, every split -------------------------------------------------------------------------
    print(f'Row -> continent (mapping {path_mapping}, md5 {md5_mapping}; tiles_per_region in {paths["map"]})')
    labels, fingerprints = {}, {}
    for split in SPLITS :
        with h5py.File(join(args.lite_dir, f'AGBD-Lite-{split}.h5'), 'r') as f :
            agbd = f['GEDI']['agbd'][:]
        n_rows = len(agbd)
        # Same hash as pangaea/datasets/agbdlite.py agbd_fingerprint: ties the labels to this exact row order.
        fingerprints[f'agbd_sha1_{split}'] = hashlib.sha1(np.ascontiguousarray(agbd).tobytes()).hexdigest()
        labels[split] = continent_labels(paths, split, n_rows)
        print(f'  {split:5s} ' + '  '.join(f'{c} {np.sum(labels[split] == ci):,}' for ci, c in enumerate(CONTINENTS)))

    # 2. Histograms of the train split -------------------------------------------------------------------------
    if args.from_cache :
        with np.load(path_hist) as z :
            assert [str(c) for c in z['names']] == CONTINENTS and np.array_equal(z['train_labels'], labels['train']), \
                f'{path_hist} was built with other continent labels; rerun without --from_cache'
            s2, sar = z['s2'], z['sar']
        print(f'Histograms from {path_hist}')
    else :
        print('Histogram pass over AGBD-Lite-train.h5')
        s2, sar = histogram_pass(join(args.lite_dir, 'AGBD-Lite-train.h5'), labels['train'])

    # 3. Gate: all train rows must reproduce agbdlite.yaml -------------------------------------------------------
    with open(join(args.pangaea_dir, 'configs', 'dataset', 'agbdlite.yaml')) as f : ref = yaml.safe_load(f)
    glob = stats_from_hist(s2.sum(0), sar.sum(0))
    print('Global SAR percentiles (dB): ' + ', '.join(f'{b} p0.1={p[0]:.3f} p99.9={p[1]:.3f}' for b, p in zip(ALOS_BANDS, glob['raw_sar_percentiles'])))
    if not check_against(glob, ref, 'global vs agbdlite.yaml') :
        sys.exit('The recipe does not reproduce configs/dataset/agbdlite.yaml on all train rows; nothing written.')
    print('Global stats reproduce configs/dataset/agbdlite.yaml.')

    # 4. Write -------------------------------------------------------------------------------------------------
    os.makedirs(args.out_dir, exist_ok = True)
    tmp = path_labels + '.tmp.npz'
    np.savez(tmp, names = np.array(CONTINENTS), mapping_md5 = md5_mapping, **labels, **fingerprints)
    os.replace(tmp, path_labels)
    print(f'Wrote {path_labels}')
    if not args.from_cache :
        tmp = path_hist + '.tmp.npz'
        np.savez_compressed(tmp, names = np.array(CONTINENTS), train_labels = labels['train'], s2 = s2, sar = sar,
                            s2_bands = np.array(S2_BANDS), alos_bands = np.array(ALOS_BANDS))
        os.replace(tmp, path_hist)
        print(f'Wrote {path_hist}')
