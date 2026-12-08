# Shell snippets shared by the launcher generators of trainfull_runs/ (training) and testfull_runs/
# (testing): the data locations, and the copy of full AGBD to the job's $TMPDIR. PANGAEA's AGBD
# dataset reads everything from one directory (dataset.root_path_cluster), but on our cluster the
# files live in four, hence the copy. The launchers then point root_path_cluster at ${TMPDIR}.

import re
from os.path import join, dirname, abspath

# The launchers run from the pangaea-bench checkout, so they cannot source config.sh. They define
# the cluster paths they need themselves, with the same names and defaults as config.sh (read from
# it here, so the two stay in sync). Each can be overridden from the environment.
_KEYS = ['AGBD_CLUSTER_WORK', 'AGBD_CLUSTER_SCRATCH', 'AGBD_CLUSTER_H5', 'AGBD_CLUSTER_AGB',
         'AGBD_CLUSTER_HELPER', 'AGBD_CLUSTER_AUX', 'AGBD_CLUSTER_DUMPS']


def _config_lines(keys) :
    with open(join(dirname(abspath(__file__)), '..', 'config.sh')) as f : text = f.read()
    lines = []
    for k in keys :
        m = re.findall(rf'^({k}="\$\{{{k}:-.*\}}")$', text, flags = re.M)
        assert len(m) == 1, f'{k}: expected one definition in config.sh, found {len(m)}'
        lines.append(m[0])
    return lines


DATA_VARS = ("# Data locations on the cluster (same names and defaults as config.sh in AGBD-GFMs);\n"
             "# override any of them from the environment, e.g. AGBD_CLUSTER_WORK=/my/work sbatch <launcher>\n"
             + "\n".join(_config_lines(_KEYS)) + "\n")

# Every auxiliary file AGBD needs for train / val / test, as (source, comment)
_FILES = [
    ("${AGBD_CLUSTER_AGB}/biomes_splits_to_name.pkl", "biomes_splits_to_name.pkl"),
    ("${AGBD_CLUSTER_HELPER}/tiles_per_region.pkl", "'tiles_per_region.pkl'"),
    ("${AGBD_CLUSTER_AUX}/aef-dwn/AEF_overlaps.pkl", "'AEF_overlaps.pkl'"),
]

STAGE_TRAIN = """# Move all of the necessary data to $TMPDIR
# 'AGBD-Lite-val.h5' (validation runs on the Lite val split: agbd.yaml has eval_lite: True)
rclone copy ${AGBD_CLUSTER_H5}/AGBD-Lite/AGBD-Lite-val.h5 ${TMPDIR} --transfers 16 --checkers 32
# all the .h5 files for training
rclone copy ${AGBD_CLUSTER_H5}/ ${TMPDIR} --include "*v4_*-20.h5" --transfers 16 --checkers 32
""" + "".join(f"# {comment}\ncp {src} ${{TMPDIR}}\n" for src, comment in _FILES)

# The test split needs the same files minus the Lite validation set. The check fails the job
# before torchrun, with the missing file named, instead of deep inside dataset instantiation.
STAGE_TEST = """# Move all of the necessary data to $TMPDIR (the same files and sources as trainfull_runs/,
# minus AGBD-Lite-val.h5, which only validation reads)
rclone copy ${AGBD_CLUSTER_H5}/ ${TMPDIR} --include "*v4_*-20.h5" --transfers 16 --checkers 32
""" + "".join(f"# {comment}\ncp {src} ${{TMPDIR}}\n" for src, comment in _FILES) + """
# Refuse to start on an incomplete copy: the exact files pangaea's AGBD opens (agbd.py fnames)
for f in biomes_splits_to_name.pkl tiles_per_region.pkl AEF_overlaps.pkl \
         data_subset-{2019,2020}-v4_{0..19}-20.h5; do
    if [ ! -f "${TMPDIR}/$f" ]; then echo "staging: ${TMPDIR}/$f is missing" >&2; exit 1; fi
done
"""
