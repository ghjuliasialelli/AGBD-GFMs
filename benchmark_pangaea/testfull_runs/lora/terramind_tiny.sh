#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --time=24:00:00
#SBATCH --output=/cluster/scratch/gsialelli/logs/pangaea-%A.txt
#SBATCH --error=/cluster/scratch/gsialelli/logs/pangaea-%A.txt
#SBATCH --mem-per-cpu=4G
#SBATCH --job-name=pangaea
#SBATCH --gpus=rtx_4090:4

# The data path below is passed via test_overrides, which only pangaea-bench's run.py from the
# test_overrides commit onwards honours; an older checkout would silently ignore it and fail at data load.
if ! grep -q "test_overrides" pangaea/run.py; then
    echo "pangaea/run.py does not support test_overrides: update the pangaea-bench checkout (agbd-release)." >&2
    exit 1
fi

# Data locations on the cluster (same names and defaults as config.sh in AGBD-GFMs);
# override any of them from the environment, e.g. AGBD_CLUSTER_WORK=/my/work sbatch <launcher>
AGBD_CLUSTER_WORK="${AGBD_CLUSTER_WORK:-/cluster/work/igp_psr/gsialelli}"
AGBD_CLUSTER_SCRATCH="${AGBD_CLUSTER_SCRATCH:-/cluster/scratch/gsialelli}"
AGBD_CLUSTER_H5="${AGBD_CLUSTER_H5:-${AGBD_CLUSTER_WORK}/Data/patches}"
AGBD_CLUSTER_AGB="${AGBD_CLUSTER_AGB:-${AGBD_CLUSTER_WORK}/Data/AGB}"
AGBD_CLUSTER_HELPER="${AGBD_CLUSTER_HELPER:-${AGBD_CLUSTER_WORK}/EcosystemAnalysis/Models/Biomes/helper}"
AGBD_CLUSTER_AUX="${AGBD_CLUSTER_AUX:-${AGBD_CLUSTER_WORK}/AGBD-GFM}"
AGBD_CLUSTER_DUMPS="${AGBD_CLUSTER_DUMPS:-${AGBD_CLUSTER_SCRATCH}/agbd_dumps}"

# Move all of the necessary data to $TMPDIR (the same files and sources as trainfull_runs/,
# minus AGBD-Lite-val.h5, which only validation reads)
rclone copy ${AGBD_CLUSTER_H5}/ ${TMPDIR} --include "*v4_*-20.h5" --transfers 16 --checkers 32
# biomes_splits_to_name.pkl
cp ${AGBD_CLUSTER_AGB}/biomes_splits_to_name.pkl ${TMPDIR}
# 'tiles_per_region.pkl'
cp ${AGBD_CLUSTER_HELPER}/tiles_per_region.pkl ${TMPDIR}
# 'AEF_overlaps.pkl'
cp ${AGBD_CLUSTER_AUX}/aef-dwn/AEF_overlaps.pkl ${TMPDIR}

# Refuse to start on an incomplete copy: the exact files pangaea's AGBD opens (agbd.py fnames)
for f in biomes_splits_to_name.pkl tiles_per_region.pkl AEF_overlaps.pkl          data_subset-{2019,2020}-v4_{0..19}-20.h5; do
    if [ ! -f "${TMPDIR}/$f" ]; then echo "staging: ${TMPDIR}/$f is missing" >&2; exit 1; fi
done

AGBD_DUMP_H5=${AGBD_CLUSTER_DUMPS}/20260930_080105_f8cb5c_terramind_tiny_lora_reg_upernet_agbd_agbd_test.h5 HYDRA_FULL_ERROR=1 TQDM_DISABLE=1 torchrun --rdzv-backend=c10d --rdzv-endpoint=localhost:0 --nnodes=1 --nproc_per_node=4 pangaea/run.py --config-name=test ckpt_dir=20260930_080105_f8cb5c_terramind_tiny_lora_reg_upernet_agbd \
    ++test_overrides.dataset.root_path_cluster=${TMPDIR}
