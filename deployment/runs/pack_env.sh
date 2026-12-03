#!/bin/bash
#SBATCH --job-name=pack_env
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2G
#SBATCH --tmp=40G                 # uv cache (~6 GB) + venv + base python + the tar (~6 GB), all node-local
#SBATCH --output=/cluster/scratch/gsialelli/logs/pack_env-%j.txt
#SBATCH --error=/cluster/scratch/gsialelli/logs/pack_env-%j.txt
# Build the AGBD-GFMs uv env from uv.lock and pack it (venv + the uv-managed Python it points to) into ONE
# tar file, so inference jobs unpack it to node-local disk instead of importing ~15k .py files from the
# network filesystem (GlobalMap measured 10-27 min per job doing that; 5 s locally).
#
#   sbatch deployment/runs/pack_env.sh [out.tar]    # on Euler, from the repo root, after every change to uv.lock
#
# Everything is built on the node's local disk ($TMPDIR): uv cache, uv-managed Python, venv, bytecode and
# the tar. The only network-filesystem I/O is reading pyproject.toml/uv.lock and writing the one finished
# tar. (The first version tarred the repo's .venv in place: 6 GB in ~49k small files on the network
# filesystem; it ran out of a 1 h limit.) The repo's own .venv is neither used nor modified.
#
# PACK_FROM_VENV=1 bash deployment/runs/pack_env.sh   packs the existing repo .venv instead (old behaviour).
#
# Jobs use the tar via ENV_TAR (see nz_aef.sh): they re-point the venv at the unpacked base Python, so the
# build location does not matter, and they refuse a tar older than uv.lock. (Ported from GlobalMap.)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"               # repo root (AGBD-GFMs/); under sbatch $0 is a spool copy
[[ -f deployment/inference_aef.py && -f uv.lock ]] || { echo "ERROR: run from the AGBD-GFMs repo root"; exit 1; }
OUT=${1:-/cluster/scratch/gsialelli/envs/agbd_gfms_env.tar}
ts() { echo "[$(date '+%F %T')] $*"; }

if [[ "${PACK_FROM_VENV:-0}" == 1 ]]; then
    VENV=$PWD/.venv
    [[ -x "$VENV/bin/python" ]] || { echo "ERROR: no .venv here: run 'uv sync' first"; exit 1; }
    ts "compileall $VENV/lib"                                  # bytecode, so no job compiles .pyc on import
    "$VENV/bin/python" -W ignore -m compileall -q -j 8 "$VENV/lib" > /dev/null 2>&1 || true
else
    [[ -n "${TMPDIR:-}" && -d "$TMPDIR" ]] || { echo "ERROR: no node-local \$TMPDIR (submit with sbatch, --tmp)"; exit 1; }
    command -v uv > /dev/null || { echo "ERROR: uv not on PATH"; exit 1; }
    module load eth_proxy 2> /dev/null || true                 # compute nodes reach PyPI / the torch index via the proxy
    W=$TMPDIR/pack_env; rm -rf "$W"; mkdir -p "$W"
    VENV=$W/.venv
    ts "uv $(uv --version | cut -d' ' -f2): sync --locked into $VENV"
    # --locked: fail rather than re-resolve if uv.lock is out of date (never writes uv.lock);
    # --no-install-project: the repo is not a package, only its dependencies are wanted.
    UV_PROJECT_ENVIRONMENT=$VENV UV_CACHE_DIR=$W/cache UV_PYTHON_INSTALL_DIR=$W/python \
    UV_PYTHON_PREFERENCE=only-managed UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 \
        uv sync --locked --no-install-project
    rm -rf "$W/cache"                                          # free the local disk before writing the tar
    ts "sync done"
fi

BASE=$(dirname "$(dirname "$(readlink -f "$VENV/bin/python")")")   # e.g. .../python/cpython-3.10.9-linux-x86_64-gnu
[[ -f "$BASE/bin/$(basename "$(readlink -f "$VENV/bin/python")")" ]] || { echo "ERROR: base python not found under $BASE"; exit 1; }
# smoke test before packing: the imports the inference job needs, from this exact env
"$VENV/bin/python" -c "import torch, numpy, rasterio, pytorch_lightning, pandas, scipy, boto3; \
print('torch', torch.__version__, 'cuda', torch.version.cuda, '| numpy', numpy.__version__, '| rasterio', rasterio.__version__)"
echo "$(basename "$BASE")" > "$VENV/.base_python_dir"

ts "tar: base $BASE + $VENV"
mkdir -p "$(dirname "$OUT")"
if [[ "${PACK_FROM_VENV:-0}" == 1 ]]; then LOCAL_TAR=$OUT.part   # no local disk assumed in that mode
else LOCAL_TAR=$W/env.tar; fi
tar -cf "$LOCAL_TAR" -C "$(dirname "$BASE")" "$(basename "$BASE")" -C "$(dirname "$VENV")" .venv
if [[ "$LOCAL_TAR" != "$OUT.part" ]]; then
    ts "copy $(du -h "$LOCAL_TAR" | cut -f1) -> $OUT"
    cp "$LOCAL_TAR" "$OUT.part"
fi
mv "$OUT.part" "$OUT"
ts "packed $(du -h "$OUT" | cut -f1) -> $OUT (base $(basename "$BASE"))"
