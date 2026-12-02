# `deployment/`: dense AGB maps with `nico_film` + AEF (New Zealand)

This folder runs the paper's AEF model, **`nico_film` 59620113-1** (3-member FiLM ensemble), over whole
AEF files to produce dense above-ground biomass maps. The first target is **New Zealand, 2020**.

The code is ported from the GlobalMap repo (`/scratch3/gsialelli/EcosystemAnalysis/Models/GlobalMap`),
which reworked AEF inference for a global map. Handover:
`GlobalMap/handover/2026-12-02_agbd_gfms_nz_deployment.md`. The paper's own code (`model/`, `data/`)
is **not** modified and still reproduces the paper; nothing here imports from `model/`.

Status (2026-12-02): **ported, file-edge neighbours added, checked offline; not yet run on real AEF files.** See
[What has been verified](#what-has-been-verified) and [Still to do](#still-to-do).

## Decisions (user, 2026-12-02)

| | Decision |
|---|---|
| Model | 59620113-1, **all 3 FiLM members**: band 1 = AGB (member mean), band 2 = STD (member spread) |
| Year | **2020** |
| Product | per-AEF-file UTM GeoTIFFs (primary) + one **NZ mosaic in NZTM2000 (EPSG:2193), 10 m**. **Chatham Islands excluded** |
| Masks | AEF nodata, plus ESA WorldCover 2020 **water (80) and snow/ice (70) → nodata**, plus no WorldCover data (open sea) → nodata |
| Where | **Euler** |

## What changed compared with `model/inference_aef.py`

All of these come from GlobalMap. The numbers are GlobalMap's measurements (its
`PLANNING/global_agb_mapping_aef.md` §6), not re-measured here unless stated.

| Topic | `model/inference_aef.py` (paper, AGBRef plots) | `deployment/` |
|---|---|---|
| Unit of work | one AEF mosaic per AGBRef plot, loaded whole | **one original AEF file** (8,192², own UTM CRS), windowed reads, no mosaicking or reprojection |
| Tiling / stitching | 512² patches, 64 px overlap, **Gaussian blending** | block-aligned tiles of 1,056² (one 1,024² file block + 2 × 16 px), **crop-and-stitch**. The margin is the receptive-field half-width, set automatically ((33 − 1) // 2 = 16 for this model, checked) |
| File edges | – (one mosaic per plot) | **margins read from the neighbouring AEF file** (`--neighbours`, deployment/ only); mirrored only where no neighbour exists |
| Seams | GlobalMap: up to **112 Mg/ha** error bands along tile boundaries | GlobalMap: **0.05 Mg/ha** max vs a single-tile prediction |
| Decode | per-pixel formula on the CPU | 64 × 256 lookup table on the GPU, bit-identical (checked here, below) |
| Precision | TF32 | fp16 autocast + channels_last + `torch.compile` |
| Orientation | input mosaics were flipped north-up beforehand | south-up AEF files are read in north-up order; outputs are north-up |
| Output | float32 | **uint16, scale 0.1, nodata 65535**; AGB + STD bands |
| QA | none | `tools/audit_outputs.py` gates every copy-out |

## Where this differs from GlobalMap's code

Files copied unchanged (sha256 and mtime of every source in `SOURCES.txt`): `inference_helper.py`, `pred_writer.py`, `models.py`, `nico_net*.py`, `biomes.py`, `wrapper.py`,
`loss.py`, `ranksim.py`, `dataset.py`, `parser.py`, `inference_residuals.py`, `tools/fetch_aef.py`,
`tools/compare_preds.py`. GlobalMap's `inference_aef.py` and `inference_ds.py` had uncommitted changes
and `pred_writer.py` was untracked: the copies are of the working tree on 2026-12-02.

Modified:

1. **AEF nodata *input* convention (`--aef_nodata_input`, default `as_data`).** This is the one
   substantive change, and it **departs from the handover**. The handover says "nodata → 0, as in
   training". That is true for GlobalMap's own models, but **not for 59620113-1**:
   - At the checkpoint date (2026-03-25), the training `dataset.py` compared AEF values against the
     whole `NODATAVALS` dict (`np.where(aef_data == NODATAVALS, 0, …)`). That is a no-op, so −128 was
     decoded like any value (→ −0.0039, normalised to **−6 to −13 per channel, median −9.6**). Checked in
     git: EcosystemAnalysis commit 87e5c03 (2026-03-25) has the no-op line; the fix landed in 79a933c
     (2026-06-11). `model/inference_aef.py` mirrors the no-op on purpose.
   - GlobalMap's lookup table feeds **0** for −128. GlobalMap's own planning note says that models
     trained on the old data keep the old behaviour, but its inference does not apply that to 59620113-1.
   - Only the −128 row of the table differs. It changes predictions only where a tile's receptive field
     (16 px = 160 m) reaches AEF nodata: coasts, file edges with nodata, zone borders.
   - `as_data` is bit-identical to `model/inference_aef.py`'s decode on all 256 × 64 values, and
     `zero` is bit-identical to GlobalMap's table (checked).
   - Output masking (`--masking true`) is unaffected: it uses the raw −128 either way.
2. **Paths** come from the repo's `config.sh` / `config.py` (`get_paths`), not hard-coded dicts.
3. **W&B configs** are read from `configs/wandb_configs.json`, which is committed. It was extracted from
   `model/eval/wandb_cache/nico_film.json` and is identical to GlobalMap's cached config (127 keys,
   0 differences). The W&B entity and project defaults are `config.WANDB_ENTITY` and `nico_film`.
4. **Imports are pinned to `deployment/`.** It goes first on `sys.path`, and the module files are
   asserted at startup. The repo root is appended for `config.py` only.
5. **Provenance:** every run writes `run_config_<time>_<pid>.json` next to its outputs (argv, git
   commit, sha256 of the code, checkpoint and statistics file, nodata convention, members).
6. `tools/audit_outputs.py`: the size is a flag (`--size`, default 8192), and every band must share
   band 1's nodata pixels. `tools/build_manifest.py`: comment only.
7. `runs/nz_aef.sh` (from `pilot_aef.sh`): all 3 members, `--aef_nodata_input as_data`, `--neighbours`,
   deployment paths, AGBD-GFMs env tar. `runs/pack_env.sh`: repo root and tar name.
8. **File edges read from the neighbouring file** (`inference_ds.py`, `inference_aef.py --neighbours`,
   `tools/build_manifest.py` → `neighbours.json`). GlobalMap mirrored a tile's 16 px margin inside the
   file at every file edge, so a 160 m band along each edge was predicted from fake context.
   - Margin pixels outside the file are now read from the adjacent file of the same zone and year, which
     shares the grid exactly (files are 81,920 m apart). Only that file's edge blocks are read, remotely
     from S3 in the job, so disk use stays bounded and no extra downloads are needed.
   - Each neighbour is checked before use: CRS, size, bands, dtype, resolution, and an origin exactly one
     file away. A mismatch stops the run.
   - Storage orientation is handled per file (south-up).
   - Mirroring is kept only where there is no neighbour. At a corner with a side neighbour but no
     diagonal one, only the axis with no data is mirrored, as if the available files were one raster.
   - Without `--neighbours` the code is bit-identical to GlobalMap's (checked).
   - Zone borders are a different grid and are not covered: files across a zone border are not neighbours.

New:

- `tools/worldcover_mask.py`: WorldCover 2020 v100 resampled onto each prediction's exact grid
  (nearest, exact transform). Classes 80/70 and WorldCover nodata/no tile → nodata in all bands. Tiles
  are downloaded once into a cache, atomically; a missing tile is recorded as "no land". Writes a
  per-file CSV of pixels removed per reason.
- `tools/finish_mosaic.py`: restores band descriptions and scales on the gdalwarp mosaic and checks
  CRS, resolution, orientation, dtype/nodata and the shared band mask. It also compares the valid area
  of the mosaic with the sum over the inputs (default tolerance 1%): dropped files fail it, and so does
  ground duplicated across zones.
- `runs/nz_postprocess.sh`: completeness against the manifest → audit → WorldCover mask → audit →
  gdalwarp mosaic (EPSG:2193, 10 m, `-tap`, bilinear, nodata excluded) → finish → overviews.
- `manifest/nz2020/` (built from the local AEF index, `build_manifest.py --year 2020 --bbox 166 -47.5 178.7 -34 --chunk 30`):
  - `manifest.csv`: the 115 selected AEF files (58S: 12, 59S: 57, 60S: 46). Per file: S3 path, year, UTM
    zone, CRS, UTM bounds, WGS84 bounds. All are 8,192² px (81.92 km); the WGS84 bounds span lon 165.0–178.9,
    lat −48.1 to −33.3, because every file intersecting the box is kept whole. The Chatham Islands are not
    included.
  - `chunk_0001.txt` … `chunk_0005.txt`: one S3 path per line, one SLURM array task each, sorted north to
    south then west to east; a chunk never mixes zones. 0001 = 58S (12), 0002–0003 = 59S (30 + 27),
    0004–0005 = 60S (30 + 16).
  - `neighbours.json`: for each file, its up to 8 adjacent files of the same zone and year, looked up in the
    full index. 652 of 920 slots are filled, all by files that are themselves in the manifest; the other 268
    have no AEF file (sea, or across a zone border). Counting shared edges only: 348 with a neighbour, 112
    without.

## How to run (Euler)

```bash
# once: repo + env (uv only)
cd <AGBD-GFMs on Euler> && git pull && uv sync
bash deployment/runs/pack_env.sh                          # -> /cluster/scratch/gsialelli/envs/agbd_gfms_env.tar
mkdir -p /cluster/scratch/gsialelli/logs

# inference: one array task per manifest chunk (download-ahead into $TMPDIR, audit, then copy-out)
sbatch --array=1-5 deployment/runs/nz_aef.sh deployment/manifest/nz2020 2020
#   -> /cluster/work/igp_psr/gsialelli/Data/AEF/deployment_nz/2020/raw/nico_film/59620113-1/<aef file>.tif

# after all tasks: completeness, audit, WorldCover mask, NZTM2000 mosaic (CPU job)
GDAL_MODULES="<Euler gdal module chain>" sbatch deployment/runs/nz_postprocess.sh 2020 deployment/manifest/nz2020
#   -> .../2020/masked/nico_film/59620113-1/*.tif and .../2020/mosaic/nz_agb_2020_nico_film_59620113-1_nztm2000_10m.tif
```

Files that inference skipped because they have no valid AEF pixel (log line "no valid pixels,
skipped") must be listed in `ALLOW_MISSING="<stem> …"` for the post-processing step. Otherwise it stops.

Locally (pf-pc28), pass `--dataset_path local --ckpt_dir /scratch3/gsialelli/EcosystemAnalysis/Models/Biomes/weights/nico_film`
(on Euler the checkpoint path comes from the run config's `model_path`). Don't use pf-pc28's network or
`/scratch`/`/scratch2` before about 2026-12-04 (GEDI V3 build).

## What has been verified

All offline on pf-pc28, 2026-12-02, with the AGBD-GFMs `.venv` (torch 2.7.1+cu118, numpy 2.2.6).

| Check | Result | Population |
|---|---|---|
| Imports resolve to `deployment/` | asserted at startup; `models`, `dataset` from `deployment/` | test import from `/tmp` |
| Lookup table `as_data` vs `model/inference_aef.py` decode + normalisation | **bit-identical** | 256 values × 64 channels |
| Lookup table `zero` vs GlobalMap | **bit-identical**; only row −128 differs from `as_data` | 256 × 64 |
| Statistics file | `AEF_statistics_2019-2020_global.pkl` (from the config) is identical to `AEF-statistics.pkl` (old path) | 64 means, 64 stds |
| Config cache vs GlobalMap cache | identical | 127 keys |
| Checkpoint load | strict key match; receptive field 33 px → margin 16 | 59620113-1 |
| Deployment vs `model/` network code | **bit-identical** output | random 3 × 64 × 96² input, CPU |
| fp16 + compile vs strict fp32 (no TF32) | mean \|diff\| 0.041, max 0.39 Mg/ha; cold compile 18 s; 0.21 s per batch of 2 tiles; peak GPU 12.0 GB | **random** input, 2 tiles of 1,056², RTX 3090, member 0. Not real AEF: validation step 2 still needed |
| WorldCover mask vs independent pixel-centre lookup | 99.9755% agree; all 49 disagreements are within 0.09 WorldCover px (< 1 m) of a WorldCover pixel edge (PROJ round-off) | 200,000 random pixels of one synthetic 3,000² raster (59S, Marlborough Sounds, tile S42E171) |
| Mask leaves kept pixels unchanged, masks STD with AGB, keeps input nodata | yes | same raster |
| Mosaic georeferencing (same gdalwarp call) | value at the same ground point, mosaic − UTM: median 0.00, max \|d\| 2 units (1 px shift = 0.4–0.7 units) | 5,000 random points on a smooth synthetic ramp |
| **Neighbour margins**: 3 × 3 grid of 1,024² files cut from the real 59GPM AEF window (stored south-up, 512² blocks), stitched, vs the same 3,072² region predicted as one file | **bit-identical** (0 differing px, both bands). Mirroring instead (GlobalMap): mean \|diff\| 0.97 Mg/ha and max 161.8 within 16 px of an internal edge, 0.000 beyond | 9.4 M px; 3 members, fp32, local files |
| Neighbour margins: first version, corners mirrored in both axes | 458 px differed (max 15.8 Mg/ha), all at the 8 points where an outer edge meets an internal edge; fixed (single-axis mirroring), then the row above | same |
| No neighbours: changed `inference_ds.py` vs GlobalMap's original | bit-identical | 9 files |
| Neighbours, `--pipeline false` vs `true` | bit-identical | 9 files |
| Wrong neighbour (east neighbour replaced by another file) | rejected before prediction (`does not continue the grid`) | 1 file |
| `nz_postprocess.sh` end to end | completeness → audit → mask → audit → mosaic → finish (area ratio 0.9988) → overviews, exit 0; the audit correctly stopped on a wrong `--size` | 1 synthetic file, `LOCAL_TEST=1` |

## Still to do

Plan (user, 2026-12-02): no separate validation phase. The first real chunk is the test.

1. **Chunk 1 alone** (`--array=1`: 12 files in 58S, with coast and the 58S/59S zone edge). It exercises what
   offline tests could not:
   - the remote `/vsis3/` neighbour reads (a failure crashes the task rather than producing wrong output);
   - time and memory with 3 members (TIMING lines vs the 2 h limit);
   - the per-task audit against the AEF inputs;
   - the Euler env, paths and checkpoint.
   Optional: one fp32 rerun of a single file, compared with `tools/compare_preds.py`, to confirm the fp16
   accuracy on NZ data.
2. If chunk 1 passes: chunks 2–5, then `nz_postprocess.sh`.
3. On the full outputs: the step across file edges (mean |difference| between the two pixels either side of an
   edge vs pairs inside a file) and across the 58S/59S and 59S/60S zone borders, with one zoomed figure of
   each; the AGB histogram; the nodata extent vs the coastline. Results go in the section below.
4. Not checked from pf-pc28: the Euler gdal module name (`GDAL_MODULES`, post-processing only).

## Caveats (state these with the map)

- **Label calibration.** AGBD (and so this model) was built on **GEDI L4A V2** (user, 2026-12-02). NZ
  lies in L4A's Australia/Oceania region, where evergreen broadleaf forest is predicted by an
  Australia-specific stratum model (EBT_Au, about 213 Australian footprints in V3). GlobalMap's finding
  that the generic EBT model gives 0.66–0.72 × the EBT_Au mean over Australia, NZ and Tasmania is a **V3**
  result (`GlobalMap/handover/2026-12-01_gedi_filter_distributions_REPORT.md`), so it doesn't apply
  directly here. Whether and how V2 applied EBT_Au to NZ is not checked. Either way, the map's level in NZ
  evergreen broadleaf forest inherits the calibration of the V2 stratum model used there. Comparing with
  NZ field plots (for example LUCAS / the national forest inventory) is optional; ask the user.
- **In-sample ground.** NZ is part of AGBD, so the map covers train-split tiles. Any GEDI accuracy
  quoted over the map must be restricted to test-split tiles (`patches/biomes_splits_to_name.pkl`).
- **Nodata context:** see change 1 above. The convention mirrors training, but predictions within
  160 m of AEF nodata rest on context the model saw only as the no-op value.
- **Snow/ice is masked (nodata), not set to 0.** That was the user's choice; GlobalMap plans 0 instead.
- `cudnn.benchmark` can change about 0.01% of pixels by 1–2 units (≤ 0.2 Mg/ha) between runs
  (GlobalMap). Accepted.
- The mosaic is bilinear-resampled from the UTM files; the per-file UTM outputs are the primary product.

## Results

_To be filled after the run: every number with its source file, population and n._
