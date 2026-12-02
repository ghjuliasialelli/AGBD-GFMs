#!/bin/bash
# Pack the AGBD-GFMs uv env (.venv + the uv-managed Python it points to) into ONE tar file, so jobs
# unpack it to node-local disk instead of importing ~17k small files from the network filesystem
# (imports took 10-27 min per job on /cluster/work with 6 jobs starting at once; 5 s locally).
#
#   bash deployment/runs/pack_env.sh [out.tar]      # on Euler, after every 'uv sync' at the repo root
#
# Jobs use it via ENV_TAR (see nz_aef.sh) and refuse a tar older than uv.lock. (Ported from GlobalMap.)
set -euo pipefail
cd "$(dirname "$0")/../.."                                    # repo root (AGBD-GFMs/)
OUT=${1:-/cluster/scratch/gsialelli/envs/agbd_gfms_env.tar}
[[ -x .venv/bin/python ]] || { echo "ERROR: no .venv here: run 'uv sync' first"; exit 1; }
BASE=$(dirname "$(dirname "$(readlink -f .venv/bin/python)")")  # e.g. ~/.local/share/uv/python/cpython-3.11.14-...
[[ -f "$BASE/bin/$(basename "$(readlink -f .venv/bin/python)")" ]] || { echo "ERROR: base python not found under $BASE"; exit 1; }
# bytecode for the venv, so no job compiles .pyc on import (uv sync installs without it). The base
# Python's stdlib is left alone: it may be a read-only system install (Euler: spack under
# /cluster/software) and already ships its bytecode; compiling it only prints SyntaxWarnings.
.venv/bin/python -W ignore -m compileall -q -j 8 .venv/lib > /dev/null 2>&1 || true
echo "base python: $BASE"
mkdir -p "$(dirname "$OUT")"
echo "$(basename "$BASE")" > .venv/.base_python_dir
tar -cf "$OUT.part" -C "$(dirname "$BASE")" "$(basename "$BASE")" -C "$PWD" .venv
mv "$OUT.part" "$OUT"
echo "packed $(du -h "$OUT" | cut -f1) -> $OUT (base $BASE)"
