"""
Build standalone AEF-Lite files: `AEF-Lite-{train,val,test}.h5`, one row per AGBD-Lite row, in AGBD-Lite order.

The AGBD-Lite AEF results in the paper were computed by reading, for Lite row r of split s,
    <region>_2020.h5 [tile] [og_idx]      with (tile, og_idx) = mapping_lite_to_og.pkl[s][r]
(model/dataset.py, AEF branch of __getitem__). This script writes exactly those rows, in that order, into one
file per split, so the Lite embeddings can be distributed without the 487 GB of per-region AEF files.

Bytes are not re-encoded: each row is copied as its raw compressed HDF5 chunk (read_direct_chunk ->
write_direct_chunk; source chunks are one patch each, gzip 4). A second pass then reads every row back
DECOMPRESSED from both files and compares them, over the whole population, before the file is renamed
into place. The stored values are the AEF int8 quantised embeddings as distributed (dequantise with
((q / 127.5) ** 2) * sign(q); -128 = nodata), i.e. the same raw values model/dataset.py reads today.

Usage:
    python -u make_aef_lite.py --src DIR_WITH_<region>_2020.h5 --mapping data/patches/AEF/mapping_lite_to_og.pkl \
        --out_dir DIR [--splits train val test]
--src can be the original per-region AEF directory or any copy holding at least the Lite chunks (a chunk that
is missing in --src makes read_direct_chunk fail, so a sparse copy cannot silently produce fill values).

Licence of the data: the AlphaEarth Foundations Satellite Embedding dataset is CC BY 4.0, attribution text
stored in every output file (ATTRIBUTION below).
"""

import argparse
import datetime
import glob
import hashlib
import os
import pickle
import time
from os.path import basename, join

import h5py
import numpy as np

ATTRIBUTION = "The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind."
CHUNK = (1, 25, 25, 64)


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''): h.update(block)
    return h.hexdigest()


def tile_to_file(src):
    """tile -> 2020 AEF file name, as model/dataset.py's initialize_mapping_aef builds it (asserting no tile is in two files)."""
    mapping = {}
    for path in sorted(glob.glob(join(src, '*_2020.h5')) + glob.glob(join(src, '*_2020_*.h5'))):
        with h5py.File(path, 'r') as f:
            for tile in f.keys():
                assert tile not in mapping, f'tile {tile} is in both {mapping[tile]} and {basename(path)}'
                mapping[tile] = basename(path)
    return mapping


def build_split(split, rows, src, t2f, out_dir, meta):
    n = len(rows)
    tiles = np.array([str(t) for t, _ in rows])
    og_idx = np.array([int(i) for _, i in rows], dtype=np.int64)
    files = sorted({t2f[t] for t in tiles})
    handles = {fn: h5py.File(join(src, fn), 'r') for fn in files}

    # every source dataset a Lite row comes from must have the layout we copy chunks into
    layout = None
    for t in np.unique(tiles):
        d = handles[t2f[t]][t]
        this = (d.shape[1:], d.dtype, d.chunks, d.compression, d.compression_opts, d.shuffle, d.fillvalue)
        assert d.chunks == CHUNK, f'{t}: chunks {d.chunks}, expected {CHUNK}'
        if layout is None: layout = this
        assert this == layout, f'{t}: layout {this} differs from {layout}'
        assert og_idx[tiles == t].max() < d.shape[0], f'{t}: index out of range'
    shape_tail, dtype, _, compression, compression_opts, shuffle, fillvalue = layout

    final = join(out_dir, f'AEF-Lite-{split}.h5')
    part = final + '.part'
    t0 = time.time()
    with h5py.File(part, 'w') as out:
        ds = out.create_dataset('AEF', shape=(n,) + shape_tail, dtype=dtype, chunks=CHUNK,
                                compression=compression, compression_opts=compression_opts, shuffle=shuffle,
                                fillvalue=fillvalue)
        out.create_dataset('tile', data=tiles.astype('S5'))
        out.create_dataset('og_index', data=og_idx)
        for r in range(n):
            mask, chunk = handles[t2f[tiles[r]]][tiles[r]].id.read_direct_chunk((int(og_idx[r]), 0, 0, 0))
            ds.id.write_direct_chunk((r, 0, 0, 0), chunk, mask)
            if r % 50000 == 0: print(f'  {split}: wrote {r:,}/{n:,} rows ({time.time() - t0:.0f} s)', flush=True)
        ds.attrs['description'] = ('AlphaEarth Foundations (AEF) 2020 embeddings for every AGBD-Lite row, in AGBD-Lite '
                                   f'{split} order. int8 quantised as distributed: dequantise ((q / 127.5) ** 2) * sign(q); -128 = nodata.')
        out.attrs.update(meta)
        out.attrs['split'] = split
        out.attrs['n_rows'] = n
    print(f'  {split}: copy done in {time.time() - t0:.0f} s, verifying all rows decompressed...', flush=True)

    # verification over the whole population, decompressed values
    t1 = time.time(); bad = 0
    with h5py.File(part, 'r') as out:
        ds = out['AEF']
        assert ds.shape[0] == n
        assert (out['tile'][:].astype(str) == tiles).all() and (out['og_index'][:] == og_idx).all()
        for r in range(n):
            a = ds[r]
            b = handles[t2f[tiles[r]]][tiles[r]][int(og_idx[r])]
            if not np.array_equal(a, b): bad += 1
            if r % 50000 == 0: print(f'  {split}: verified {r:,}/{n:,} ({time.time() - t1:.0f} s, mismatches so far {bad})', flush=True)
    for h in handles.values(): h.close()
    if bad:
        raise SystemExit(f'{split}: {bad} rows differ from the source, {part} left in place for inspection, NOT renamed')
    os.replace(part, final)
    print(f'  {split}: OK, {n:,}/{n:,} rows identical -> {final} ({os.path.getsize(final) / 1e9:.2f} GB, md5 {md5(final)})', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', required=True)
    p.add_argument('--mapping', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    a = p.parse_args()

    with open(a.mapping, 'rb') as f: mapping = pickle.load(f)
    t2f = tile_to_file(a.src)
    meta = {'attribution': ATTRIBUTION, 'license': 'CC-BY-4.0 (AEF data)',
            'source': 'AlphaEarth Foundations Satellite Embedding, 2020, via source.coop tge-labs/aef; '
                      'AGBD patches extracted by data/aef/create_patches.py',
            'mapping_lite_to_og_md5': md5(a.mapping), 'created': datetime.datetime.now().isoformat(timespec='seconds'),
            'created_by': 'data/aef/make_aef_lite.py'}
    print(f'mapping md5 {meta["mapping_lite_to_og_md5"]}, {len(t2f)} tiles in --src', flush=True)
    for split in a.splits:
        rows = mapping[split]
        missing = {str(t) for t, _ in rows} - set(t2f)
        assert not missing, f'{split}: tiles missing from --src: {sorted(missing)[:10]}'
        print(f'{split}: {len(rows):,} rows from {len({str(t) for t, _ in rows})} tiles', flush=True)
        build_split(split, rows, a.src, t2f, a.out_dir, meta)


if __name__ == '__main__':
    main()
