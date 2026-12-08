#!/bin/bash
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=/cluster/scratch/gsialelli/logs/aef-dwn-%A_%a.out
#SBATCH --error=/cluster/scratch/gsialelli/logs/aef-dwn-%A_%a.out
#SBATCH --mem-per-cpu=1G
#SBATCH --array=1

##################################################################################################################
# Main settings

year="None"
num_workers=$((5 * SLURM_CPUS_PER_TASK))

################################################################################################################################
# Get the i-th region

#regions=("California" "Cuba" "Paraguay" "UnitedRepublicofTanzania" "Ghana" "Austria" "Greece" "Nepal" "ShaanxiProvince" "NewZealand" "FrenchGuiana")
regions=("missing")
num_regions=${#regions[@]}
region=${regions[$SLURM_ARRAY_TASK_ID-1]}

##################################################################################################################
# Establish paths

# --- AGBD-GFMs config ----------------------------------------------------------
# Locate config.sh at the repo root (walk up from the working directory) and source it.
_agbd_dir="$(pwd)"
while [ "$_agbd_dir" != "/" ] && [ ! -f "$_agbd_dir/config.sh" ]; do _agbd_dir="$(dirname "$_agbd_dir")"; done
if [ ! -f "$_agbd_dir/config.sh" ]; then echo "config.sh not found; run from inside the AGBD-GFMs repo" >&2; exit 1; fi
source "$_agbd_dir/config.sh"
path_txt="${AGBD_REPO}/data/aef/region_AEF_files"

if [[ "$AGBD_ENV" == "cluster" ]]; then
    # Check if SLURM_ARRAY_TASK_MIN is 1
    if [ "$SLURM_ARRAY_TASK_MIN" -ne 1 ]; then
        echo "Assertion failed: SLURM_ARRAY_TASK_MIN is not equal to 1" >&2
        exit 1
    fi
    # Check if SLURM_ARRAY_TASK_MAX is equal to the length of the array
    if [ "$SLURM_ARRAY_TASK_MAX" -ne "$num_regions" ]; then
        echo "Assertion failed: SLURM_ARRAY_TASK_MAX is not equal to the length of the array" >&2
        exit 1
    fi
    conda activate awsenv
    output_dir="${AGBD_CLUSTER_SCRATCH}/Data/AEF"
else
    output_dir="${AGBD_LOCAL_AEF}"
fi

##################################################################################################################
# Launch the download

python download.py  --region $region \
                    --output_dir $output_dir \
                    --num_workers $num_workers \
                    --year $year \
                    --path_txt $path_txt