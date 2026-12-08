"""

Install a downloaded copy of the paper's data record (ETH Research Collection) into the places this
repository reads from. Download the record (all of it, or only the folders you need), then run:

    python data/install_record.py /path/to/record                       # symlink everything, check md5s
    python data/install_record.py /path/to/record --parts figure_inputs  # only some parts
    python data/install_record.py /path/to/record --copy                 # copy instead of symlink
    python data/install_record.py /path/to/record --pangaea_dir /path/to/pangaea-bench   # also the GFM parts

Where each part goes (paths from config.sh, so your overrides there are respected):

    embeddings/AEF/AEF-Lite-*.h5          -> $AGBD_LOCAL_AEF_H5      (default data/patches/AEF/)
    embeddings/TESSERA/TESSERA-Lite-*.h5  -> $AGBD_LOCAL_TESSERA_H5  (default data/patches/TESSERA/)
    checkpoints/model/<arch>/*.ckpt       -> $AGBD_LOCAL_CKPT/<arch>/ (default data/weights/<arch>/)
    figure_inputs/                        -> $AGBD_FIGURE_INPUTS     (default data/figure_inputs/)
    encoder_weights/*                     -> <pangaea_dir>/pretrained_models/   (needs --pangaea_dir)
    checkpoints/pangaea/<run_dir>/        -> <pangaea_dir>/<run_dir>/           (needs --pangaea_dir)

The statistics and mapping files the embeddings need are already in the repository (data/patches/AEF/,
data/patches/TESSERA/). Before installing anything, every file of the selected parts is checked against the
md5 in the record's MANIFEST.csv (skip with --no_verify). An existing different file at a destination is never
overwritten (use --force).

"""

###################################################################################################
# Imports

import argparse
import csv
import hashlib
import os
import shutil
import sys
from os.path import join, exists, dirname, abspath, isdir, samefile

sys.path.insert(0, dirname(dirname(abspath(__file__))))
from config import CFG, FIGURE_INPUTS

PARTS = ['embeddings', 'checkpoints', 'figure_inputs', 'encoder_weights', 'pangaea']

###################################################################################################
# Helper functions

def destinations(pangaea_dir) :
    """(record prefix, destination dir, part) for every installable folder."""
    out = [('embeddings/AEF', CFG['AGBD_LOCAL_AEF_H5'], 'embeddings'),
           ('embeddings/TESSERA', CFG['AGBD_LOCAL_TESSERA_H5'], 'embeddings'),
           ('checkpoints/model', CFG['AGBD_LOCAL_CKPT'], 'checkpoints'),
           ('figure_inputs', FIGURE_INPUTS, 'figure_inputs')]
    if pangaea_dir :
        out += [('encoder_weights', join(pangaea_dir, 'pretrained_models'), 'encoder_weights'),
                ('checkpoints/pangaea', pangaea_dir, 'pangaea')]
    return out


def md5(path) :
    h = hashlib.md5()
    with open(path, 'rb') as f :
        for block in iter(lambda : f.read(1 << 24), b'') : h.update(block)
    return h.hexdigest()


def place(src, dst, copy, force) :
    """Symlink (or copy) src to dst. Returns 'new', 'same' or raises if dst is a different file."""
    if exists(dst) or os.path.islink(dst) :
        if exists(dst) and samefile(src, dst) : return 'same'
        if not force : raise FileExistsError(f'{dst} exists and is not {src} (use --force to replace it)')
        os.remove(dst)
    os.makedirs(dirname(dst), exist_ok = True)
    if copy : shutil.copy2(src, dst)
    else : os.symlink(abspath(src), dst)
    return 'new'

###################################################################################################
# Code execution

def main() :
    p = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    p.add_argument('record', help = 'folder holding the downloaded record (with MANIFEST.csv)')
    p.add_argument('--parts', nargs = '+', choices = PARTS, default = PARTS)
    p.add_argument('--pangaea_dir', default = None, help = 'checkout of the PANGAEA fork (for encoder_weights and pangaea)')
    p.add_argument('--copy', action = 'store_true', help = 'copy the files instead of symlinking them')
    p.add_argument('--no_verify', action = 'store_true', help = 'skip the md5 check')
    p.add_argument('--force', action = 'store_true', help = 'replace different files already at a destination')
    a = p.parse_args()

    manifest = join(a.record, 'MANIFEST.csv')
    if not exists(manifest) : sys.exit(f'{manifest} not found: point this script at the record folder')
    rows = list(csv.DictReader(open(manifest)))

    plan, absent = [], 0
    for prefix, dest, part in destinations(a.pangaea_dir) :
        if part not in a.parts : continue
        for r in rows :
            if not r['path'].startswith(prefix + '/') : continue
            src = join(a.record, r['path'])
            if not exists(src) : absent += 1; continue          # that folder was not downloaded
            plan.append((src, join(dest, r['path'][len(prefix) + 1:]), r))
    wanted_gfm = {'encoder_weights', 'pangaea'} & set(a.parts)
    if wanted_gfm and not a.pangaea_dir and set(a.parts) != set(PARTS) :
        sys.exit('encoder_weights / pangaea need --pangaea_dir')
    if not plan : sys.exit('nothing to install: none of the selected parts is in the record folder')
    print(f'{len(plan)} files to install' + (f' ({absent} listed in MANIFEST.csv but not downloaded, skipped)' if absent else ''))

    if not a.no_verify :
        bad = []
        for i, (src, _, r) in enumerate(plan) :
            if os.path.getsize(src) != int(r['bytes']) or md5(src) != r['md5'] : bad.append(r['path'])
            if (i + 1) % 25 == 0 : print(f'  checked {i + 1}/{len(plan)}', flush = True)
        if bad : sys.exit(f'{len(bad)} files do not match MANIFEST.csv (incomplete download?): {bad[:5]}')
        print(f'  all {len(plan)} files match MANIFEST.csv')

    counts = {'new' : 0, 'same' : 0}
    for src, dst, _ in plan : counts[place(src, dst, a.copy, a.force)] += 1
    print(f'installed {counts["new"]} files ({"copied" if a.copy else "symlinked"}), {counts["same"]} already in place')
    for prefix, dest, part in destinations(a.pangaea_dir) :
        if part in a.parts and any(d.startswith(dest + os.sep) for _, d, _ in plan) : print(f'  {prefix + "/":22s} -> {dest}')
    if not a.pangaea_dir and {'encoder_weights', 'pangaea'} & set(a.parts) :
        print('  (encoder_weights / pangaea skipped: pass --pangaea_dir to install them into the PANGAEA fork)')


if __name__ == '__main__' :
    main()
