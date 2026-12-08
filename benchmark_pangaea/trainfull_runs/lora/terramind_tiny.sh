#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --time=120:00:00
#SBATCH --output=/cluster/scratch/gsialelli/logs/pangaea-%A.txt
#SBATCH --error=/cluster/scratch/gsialelli/logs/pangaea-%A.txt
#SBATCH --mem-per-cpu=4G
#SBATCH --job-name=pangaea
#SBATCH --gpus=rtx_4090:4

# Data locations on the cluster (same names and defaults as config.sh in AGBD-GFMs);
# override any of them from the environment, e.g. AGBD_CLUSTER_WORK=/my/work sbatch <launcher>
AGBD_CLUSTER_WORK="${AGBD_CLUSTER_WORK:-/cluster/work/igp_psr/gsialelli}"
AGBD_CLUSTER_SCRATCH="${AGBD_CLUSTER_SCRATCH:-/cluster/scratch/gsialelli}"
AGBD_CLUSTER_H5="${AGBD_CLUSTER_H5:-${AGBD_CLUSTER_WORK}/Data/patches}"
AGBD_CLUSTER_AGB="${AGBD_CLUSTER_AGB:-${AGBD_CLUSTER_WORK}/Data/AGB}"
AGBD_CLUSTER_HELPER="${AGBD_CLUSTER_HELPER:-${AGBD_CLUSTER_WORK}/EcosystemAnalysis/Models/Biomes/helper}"
AGBD_CLUSTER_AUX="${AGBD_CLUSTER_AUX:-${AGBD_CLUSTER_WORK}/AGBD-GFM}"
AGBD_CLUSTER_DUMPS="${AGBD_CLUSTER_DUMPS:-${AGBD_CLUSTER_SCRATCH}/agbd_dumps}"

# Move all of the necessary data to $TMPDIR
# 'AGBD-Lite-val.h5' (validation runs on the Lite val split: agbd.yaml has eval_lite: True)
rclone copy ${AGBD_CLUSTER_H5}/AGBD-Lite/AGBD-Lite-val.h5 ${TMPDIR} --transfers 16 --checkers 32
# all the .h5 files for training
rclone copy ${AGBD_CLUSTER_H5}/ ${TMPDIR} --include "*v4_*-20.h5" --transfers 16 --checkers 32
# biomes_splits_to_name.pkl
cp ${AGBD_CLUSTER_AGB}/biomes_splits_to_name.pkl ${TMPDIR}
# 'tiles_per_region.pkl'
cp ${AGBD_CLUSTER_HELPER}/tiles_per_region.pkl ${TMPDIR}
# 'AEF_overlaps.pkl'
cp ${AGBD_CLUSTER_AUX}/aef-dwn/AEF_overlaps.pkl ${TMPDIR}

HYDRA_FULL_ERROR=1 torchrun --rdzv-backend=c10d --rdzv-endpoint=localhost:0 --nnodes=1 --nproc_per_node=4 pangaea/run.py  --config-name=train  dataset=agbd  encoder=terramind_tiny  decoder=reg_upernet  preprocessing=reg_resize  criterion=mse  task=regression finetune=true lora=default batch_size=32 num_workers=6 test_num_workers=6 test_batch_size=32 use_wandb=True task.trainer.eval_interval=0.25 dataset.root_path_cluster=${TMPDIR} task.trainer.log_interval=100
