#!/bin/bash
#SBATCH --job-name=nz_post
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G          # 32 GB: one 8192^2 file (2 bands) + WorldCover on its grid is < 1 GB; gdalwarp -wm 4096
#SBATCH --output=/cluster/scratch/gsialelli/logs/nz_post-%j.txt
#SBATCH --error=/cluster/scratch/gsialelli/logs/nz_post-%j.txt

# New Zealand post-processing, after every task of nz_aef.sh has finished:
#   (1) completeness: every manifest file has a prediction (files the inference skipped as all-nodata
#       must be listed in ALLOW_MISSING, after checking the "no valid pixels, skipped" log line);
#   (2) audit the raw per-file UTM predictions (the per-task audit also checked them against the AEF inputs);
#   (3) WorldCover 2020 mask (water 80 + snow/ice 70 + no WorldCover -> nodata) -> masked/, audited again;
#   (4) NZ mosaic: gdalwarp of the masked files to NZTM2000 (EPSG:2193), 10 m, bilinear, uint16 x 0.1,
#       nodata 65535; band scales/descriptions restored, overviews added; written to .part, then renamed.
#
#   sbatch deployment/runs/nz_postprocess.sh 2020 deployment/manifest/nz2020        # from the repo root
#
# The per-file UTM outputs (raw/ and masked/) stay the primary product; the mosaic is derived from masked/.
set -euo pipefail
YEAR=${1:?usage: nz_postprocess.sh <year> <manifest_dir>}
MANIFEST=${2:?manifest dir}
MODEL=59620113-1; ARCH=nico_film
OUT_ROOT=${OUT_ROOT:-/cluster/work/igp_psr/gsialelli/Data/AEF/deployment_nz}
RAW=$OUT_ROOT/$YEAR/raw/$ARCH/$MODEL
MASKED=$OUT_ROOT/$YEAR/masked/$ARCH/$MODEL
MOSAIC_DIR=$OUT_ROOT/$YEAR/mosaic
MOSAIC=$MOSAIC_DIR/nz_agb_${YEAR}_${ARCH}_${MODEL}_nztm2000_10m.tif
WC_DIR=${WC_DIR:-/cluster/work/igp_psr/gsialelli/Data/WorldCover/v100_2020}   # WorldCover tile cache
ALLOW_MISSING=${ALLOW_MISSING:-}          # space-separated AEF file stems the inference skipped as all-nodata
LOCAL_TEST=${LOCAL_TEST:-0}
AUDIT_ARGS=${AUDIT_ARGS:-}                # extra audit_outputs.py flags (e.g. --max_agb 1500)

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"            # repo root (AGBD-GFMs/)
[[ -f deployment/inference_aef.py ]] || { echo "ERROR: run from the AGBD-GFMs repo root"; exit 1; }
if [[ "$LOCAL_TEST" != 1 ]]; then
    module load eth_proxy                                 # WorldCover tiles are downloaded on first use
    source .venv/bin/activate
    command -v gdalwarp > /dev/null || module load ${GDAL_MODULES:-gdal}   # set GDAL_MODULES to Euler's gdal module chain
fi
command -v gdalwarp > /dev/null || { echo "ERROR: gdalwarp not found (set GDAL_MODULES)"; exit 1; }
echo "gdalwarp: $(gdalwarp --version)"
mkdir -p "$MASKED" "$MOSAIC_DIR" "$OUT_ROOT/$YEAR/logs"

# (1) completeness
missing=()
while read -r p; do
    [[ -z "$p" ]] && continue
    stem=$(basename "${p%.tiff}")
    [[ -f "$RAW/$stem.tif" ]] && continue
    [[ " $ALLOW_MISSING " == *" $stem "* ]] && { echo "allowed missing (all-nodata): $stem"; continue; }
    missing+=("$stem")
done < <(cat "$MANIFEST"/chunk_*.txt)
n_manifest=$(cat "$MANIFEST"/chunk_*.txt | grep -c .)
n_raw=$(ls "$RAW"/*.tif | wc -l)
echo "COMPLETENESS manifest=$n_manifest predictions=$n_raw missing=${#missing[@]}"
[[ ${#missing[@]} -eq 0 ]] || { printf 'MISSING %s\n' "${missing[@]}"; exit 1; }

# (2) audit the raw predictions
python -u deployment/tools/audit_outputs.py "$RAW" $AUDIT_ARGS
cp "$RAW/audit.csv" "$OUT_ROOT/$YEAR/logs/audit_raw.csv"

# (3) WorldCover mask, then audit the masked files
python -u deployment/tools/worldcover_mask.py "$RAW" "$MASKED" --wc_dir "$WC_DIR" --classes 80 70 --mask_wc_nodata true
python -u deployment/tools/audit_outputs.py "$MASKED" $AUDIT_ARGS
cp "$MASKED/worldcover_mask.csv" "$MASKED/audit.csv" "$OUT_ROOT/$YEAR/logs/"
[[ $(ls "$MASKED"/*.tif | wc -l) -eq $n_raw ]] || { echo "ERROR: masked/ does not hold one file per prediction"; exit 1; }

# (4) mosaic. Files of one zone tile exactly and zones do not overlap (AEF files are clipped to their zone),
# so no source pixel is duplicated; nodata is excluded from the bilinear kernel.
t=$(date +%s)
PART="$MOSAIC_DIR/.$(basename "$MOSAIC").part"
rm -f "$PART"
gdalwarp -of GTiff -t_srs EPSG:2193 -tr 10 10 -tap -r bilinear -srcnodata 65535 -dstnodata 65535 -ot UInt16 \
    -wo UNIFIED_SRC_NODATA=YES -wo NUM_THREADS=ALL_CPUS -multi -wm 4096 \
    -co TILED=YES -co BLOCKXSIZE=512 -co BLOCKYSIZE=512 -co COMPRESS=DEFLATE -co PREDICTOR=2 -co BIGTIFF=YES \
    "$MASKED"/*.tif "$PART"
python -u deployment/tools/finish_mosaic.py "$PART" --like "$(ls "$MASKED"/*.tif | head -1)"
gdaladdo -r average --config COMPRESS_OVERVIEW DEFLATE --config PREDICTOR_OVERVIEW 2 "$PART" 4 16 64 256
mv "$PART" "$MOSAIC"
[[ -f "$PART.ovr" ]] && mv "$PART.ovr" "$MOSAIC.ovr"
echo "MOSAIC $MOSAIC $(du -h "$MOSAIC" | cut -f1) in $(( $(date +%s) - t )) s"
