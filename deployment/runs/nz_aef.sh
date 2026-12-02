#!/bin/bash
#SBATCH --job-name=nz_aef
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3G          # 24 GB; GlobalMap measured peak (PSS) 7-14 GB with 1 member (3 members: + 2 accumulators of 8192^2 float32, on the GPU)
#SBATCH --gpus=rtx_4090:1
#SBATCH --tmp=50G                 # bounded: env 6 GB + <= MAX_AHEAD inputs (~4 GB each) + outputs
#SBATCH --output=/cluster/scratch/gsialelli/logs/nz_aef-%A_%a.txt
#SBATCH --error=/cluster/scratch/gsialelli/logs/nz_aef-%A_%a.txt

# New Zealand AEF -> AGB inference (deployment/, ported from GlobalMap's runs/inference/pilot_aef.sh).
# One SLURM array task = one manifest chunk (neighbouring AEF files of one UTM zone and year).
#
#   python -u deployment/tools/build_manifest.py --year 2020 --bbox 166 -47.5 178.7 -34 \
#          --chunk 30 --out deployment/manifest/nz2020          # done: committed, 115 files, 5 chunks
#   mkdir -p /cluster/scratch/gsialelli/logs
#   sbatch --array=1-5 deployment/runs/nz_aef.sh deployment/manifest/nz2020 2020      # from the repo root
#
# Then deployment/runs/nz_postprocess.sh (audit, WorldCover mask, NZTM2000 mosaic).
#
# Per task: (1) download the chunk to node-local $TMPDIR while (2) predicting every file (model loaded once;
# download-ahead: each file is predicted as soon as it has arrived),
# (3) audit the predictions against their inputs, (4) only if the audit passes, copy them to
# OUT_ROOT/<year>/. Logs: FETCH / TIMING ("waited ... s" = the GPU waited for a download) / AUDIT lines, plus
# OUT_ROOT/<year>/logs/<manifest>_<task>_{fetch_log,audit}.csv.
set -euo pipefail
MANIFEST=${1:?usage: sbatch --array=1-N pilot_aef.sh <manifest_dir> <year>}
YEAR=${2:?year}
TASK=${SLURM_ARRAY_TASK_ID:-1}
CHUNK=$(printf "%s/chunk_%04d.txt" "$MANIFEST" "$TASK")

# Model: nico_film FiLM ensemble 59620113-1, ALL 3 members (bands AGB = member mean, STD = member spread)
MODEL=59620113-1; ARCH=nico_film; PROJECT=nico_film
# AEF nodata INPUT pixels are fed as 59620113-1 was trained (no-op mask; see README). Output nodata: --masking true.
NODATA_INPUT=as_data
# Tile margins at file edges are read from the neighbouring file ($MANIFEST/neighbours.json, read remotely from S3:
# only its edge blocks); mirrored only where there is no neighbour (sea, zone border).
OUT_ROOT=${OUT_ROOT:-/cluster/work/igp_psr/gsialelli/Data/AEF/deployment_nz}
DATASET_PATH=${DATASET_PATH:-cluster}           # LOCAL_TEST=1 DATASET_PATH=local ... for a dry run off the cluster
EXTRA_INF_ARGS=${EXTRA_INF_ARGS:-}              # e.g. --ckpt_dir <local checkpoint dir>
NUM_WORKERS=${NUM_WORKERS:-4}                   # DataLoader workers (read + decode tiles)
BATCH_SIZE=${BATCH_SIZE:-2}                     # tiles per forward pass (1056 px tiles: ~6 GB GPU each)
PRECISION=${PRECISION:-fp16}                    # fp16: ~2x faster than tf32, mean |diff| vs fp32 0.03 Mg/ha (46 files)
COMPILE=${COMPILE:-true}                        # torch.compile: GPU part ~3x faster than tf32 with fp16
# compiled kernels are cached here, so only the first job on a given setup pays the ~1 min compile
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/cluster/scratch/gsialelli/.cache/torchinductor}
# W&B run configs: committed in the repo, so no W&B access is needed
CONFIG_CACHE=${CONFIG_CACHE:-deployment/configs/wandb_configs.json}
OUT_DIR=$OUT_ROOT/$YEAR/raw/$ARCH/$MODEL           # per-file UTM predictions, before the WorldCover mask
LOG_DIR=$OUT_ROOT/$YEAR/logs

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"            # repo root (AGBD-GFMs/)
[[ -f deployment/inference_aef.py ]] || { echo "ERROR: submit from the AGBD-GFMs repo root"; exit 1; }
: "${TMPDIR:?TMPDIR must be set (node-local scratch; request it with --tmp)}"
[[ "${LOCAL_TEST:-0}" != 1 ]] && module load eth_proxy   # compute nodes reach the internet through the ETH proxy
# Python env: unpack the packed AGBD-GFMs uv env to node-local disk (deployment/runs/pack_env.sh). GlobalMap
# measured 10-27 min per job importing from .venv on the network filesystem; ENV_TAR= (empty) falls back to .venv.
ENV_TAR=${ENV_TAR-/cluster/scratch/gsialelli/envs/agbd_gfms_env.tar}
if [[ -n "$ENV_TAR" ]]; then
    [[ -f "$ENV_TAR" ]] || { echo "ERROR: $ENV_TAR missing: run 'bash deployment/runs/pack_env.sh' (or set ENV_TAR= to use .venv)"; exit 1; }
    [[ "$ENV_TAR" -nt uv.lock ]] || { echo "ERROR: $ENV_TAR is older than uv.lock: re-run pack_env.sh"; exit 1; }
    t=$(date +%s); E=$TMPDIR/env; mkdir -p "$E"; tar -xf "$ENV_TAR" -C "$E"
    B=$E/$(cat "$E/.venv/.base_python_dir")
    PYBIN=$(basename "$(readlink "$E/.venv/bin/python")")         # e.g. python3.11
    ln -sfn "$B/bin/$PYBIN" "$E/.venv/bin/python"                 # re-point the venv at the unpacked base python
    sed -i "s|^home = .*|home = $B/bin|" "$E/.venv/pyvenv.cfg"
    export VIRTUAL_ENV=$E/.venv PATH=$E/.venv/bin:$PATH; unset PYTHONHOME
    python -c "import sys; assert sys.prefix == '$E/.venv' and sys.base_prefix == '$B', (sys.prefix, sys.base_prefix)"
    echo "ENV unpacked $(du -sh "$E" | cut -f1) to node-local disk in $(( $(date +%s) - t )) s"
elif [[ "${LOCAL_TEST:-0}" != 1 ]]; then
    source .venv/bin/activate
fi
# Data go to $TMPDIR; Python's own temp files (multiprocessing sockets of the DataLoader workers) go
# to a short path: socket paths are limited to ~108 characters and a long $TMPDIR breaks the workers.
PYTMP=$(mktemp -d /tmp/aef.XXXXXX); trap 'rm -rf "$PYTMP"' EXIT
[[ -f "$CHUNK" ]] || { echo "ERROR: missing $CHUNK"; exit 1; }
mkdir -p "$OUT_DIR" "$LOG_DIR"
tag="$(basename "$MANIFEST")_$(printf %04d "$TASK")"
echo "task $TASK on $(hostname): $(wc -l < "$CHUNK") files from $CHUNK -> $OUT_DIR"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "RESOURCES cpus=${SLURM_CPUS_PER_TASK:-?} mem_per_cpu_mb=${SLURM_MEM_PER_CPU:-?} num_workers=$NUM_WORKERS batch_size=$BATCH_SIZE precision=$PRECISION compile=$COMPILE tmpdir=$TMPDIR"
echo "TMPDIR fstype=$(stat -f -c %T "$TMPDIR") size=$(df -h --output=size "$TMPDIR" | tail -1 | tr -d ' ')   # tmpfs = RAM-backed: downloads count as job memory"

# Skip the task if every output already exists (re-runs only redo missing files' chunks)
missing=0
while read -r p; do [[ -z "$p" ]] && continue; [[ -f "$OUT_DIR/$(basename "${p%.tiff}").tif" ]] || missing=$((missing + 1)); done < "$CHUNK"
if [[ $missing -eq 0 ]]; then echo "all outputs exist, nothing to do"; exit 0; fi

# (1)+(2) download in the background while predicting (download-ahead): inference takes the files in
# chunk order and waits for each one to be complete (the fetcher writes <name>.part, then renames).
IN=$TMPDIR/aef; PRED=$TMPDIR/preds
mkdir -p "$IN"
IN_FILES=()
while read -r p; do [[ -n "$p" ]] && IN_FILES+=("$IN/$(basename "$p")"); done < "$CHUNK"
t0=$(date +%s); echo "STAMP download+inference start $(date +%T)"
# Bounded disk: at most MAX_AHEAD inputs on disk or downloading; inference replaces each predicted input by a
# 1-band stub in $IN/stubs (all the audit needs) and deletes it. (Scale test: unbounded download-ahead filled
# a node's local disk.)
MAX_AHEAD=${MAX_AHEAD:-6}
python -u deployment/tools/fetch_aef.py "$CHUNK" "$IN" --parallel_files 4 --threads_per_file 16 --max_ahead "$MAX_AHEAD" &   # 64 streams (~420 MB/s per node measured)
FETCH_PID=$!
# Peak disk held by the inputs (bounded by MAX_AHEAD): sampled every 5 s while downloads/inference run
( peak=0; while kill -0 "$FETCH_PID" 2>/dev/null || [[ -f "$IN/.infer_running" ]]; do
    u=$(du -sb "$IN" 2>/dev/null | cut -f1); (( u > peak )) && peak=$u; echo "$peak" > "$IN/.disk_peak"; sleep 5
  done ) &
DISK_PID=$!
touch "$IN/.infer_running"

TMPDIR="$PYTMP" python -u deployment/inference_aef.py --models "$MODEL" --arch "$ARCH" --project "$PROJECT" --aef_nodata_input "$NODATA_INPUT" \
       --dataset_path "$DATASET_PATH" --saving_dir "$PRED" --year "$YEAR" --tile_name nz --method none \
       --neighbours "$MANIFEST/neighbours.json" \
       --input_files "${IN_FILES[@]}" --wait_for_inputs 3600 --stub_inputs "$IN/stubs" --windowed true --gpu_decode true --skip_nodata true --stitch crop \
       --batch_size "$BATCH_SIZE" --num_workers "$NUM_WORKERS" --precision "$PRECISION" --compile "$COMPILE" --config_cache "$CONFIG_CACHE" \
       --dtype uint16 --masking true $EXTRA_INF_ARGS \
  || { echo "ERROR: inference failed"; kill "$FETCH_PID" "$DISK_PID" 2>/dev/null || true; exit 1; }
wait "$FETCH_PID" || { echo "ERROR: download failed"; exit 1; }   # inference waited for every file, but check anyway
rm -f "$IN/.infer_running"; wait "$DISK_PID" 2>/dev/null || true
echo "DISK peak_input_gb=$(awk '{printf "%.1f", $1/1e9}' "$IN/.disk_peak" 2>/dev/null) max_ahead=$MAX_AHEAD"
cp "$IN/fetch_log.csv" "$LOG_DIR/${tag}_fetch_log.csv"
echo "PHASE download+inference seconds=$(( $(date +%s) - t0 ))"
echo "STAMP download+inference end $(date +%T)"

# (3) audit against the inputs, (4) publish only if everything passed
python -u deployment/tools/audit_outputs.py "$PRED" --sources "$IN/stubs"
cp "$PRED/audit.csv" "$LOG_DIR/${tag}_audit.csv"
for f in "$PRED/$ARCH/$MODEL"/*.tif; do              # copy, then rename: atomic per file
    cp "$f" "$OUT_DIR/.$(basename "$f").part" && mv "$OUT_DIR/.$(basename "$f").part" "$OUT_DIR/$(basename "$f")"
done
cp "$PRED/$ARCH/$MODEL"/run_config_*.json "$LOG_DIR/" 2>/dev/null || true
echo "DONE task $TASK: $(ls "$PRED/$ARCH/$MODEL"/*.tif | wc -l) files -> $OUT_DIR"
