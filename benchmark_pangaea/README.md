# PANGAEA benchmark

This folder contains the launchers of the GFM benchmark. The benchmark itself runs in the
[PANGAEA](https://github.com/VMarsocci/pangaea-bench) framework, from our fork, which has the AGBD /
AGBD-Lite dataset classes and the encoder code.

The launchers cover:
- the 11 optical GFMs on AGBD-Lite, with a frozen encoder (`train_runs/frozen/`) and with LoRA
  (`train_runs/lora/`);
- three GFMs with L-band SAR as an extra input (`croma_joint`, `dofa_joint`, `terramind_tiny`), with
  LoRA on AGBD-Lite (the "+SAR" runs, also in `train_runs/lora/`);
- three GFMs on the multi-temporal AGBD-MT Lite, with LoRA (`train_runs/mt_lora/`);
- TerraMind (+SAR, LoRA) trained on full AGBD (`trainfull_runs/lora/`), and its geographic
  hold-out runs (`trainfull_runs/lora_holdout/`).


## The fork

- Repository: https://github.com/ghjuliasialelli/pangaea-bench
- Branch: `agbd-release`
- Commit: `b2f39b2bdf54172d2c6d2757d9de455cc0f8cf7f`

```bash
git clone https://github.com/ghjuliasialelli/pangaea-bench.git
cd pangaea-bench
git checkout b2f39b2
```

Then follow the fork's README to install the environment.

Compared to upstream PANGAEA (commit `ca19b83`), the fork adds:
- the datasets `agbdlite.py`, `agbdlite_mt.py`, `agbdlite-seg.py` and `agbd.py`, with their configs
  (including `agbd-{cross,within}-<Region>.yaml` for the geographic runs);
- the Prithvi-2 and TerraMind encoders, the `dofa_optical` / `dofa_joint` configs, and fixes for
  SpectralGPT and the Prithvi weight loading;
- in the engine: validation more than once per epoch (fractional `eval_interval`), `test_overrides`,
  the R² metric, and the per-sample prediction dump (`AGBD_DUMP_H5`).

The fork is under GPL-3.0, like upstream PANGAEA. The sources and licences of the encoder weights
are listed in [`ATTRIBUTION.md`](ATTRIBUTION.md). `check_encoder_weights.py` checks that the
pretrained weights of each encoder actually load (PANGAEA loads them with `strict=False`, so a
mismatch does not raise an error).

### SAR input

The ALOS PALSAR-2 bands (HH, HV) are given to the encoders under the names `VV` / `VH`, so that the
Sentinel-1 encoders take them as co-pol and cross-pol inputs. Note that PALSAR-2 is L-band and
Sentinel-1 is C-band.

`croma_joint` and `terramind_tiny` use the same weight files as `croma_optical` and
`terramind_optical_tiny`. The paper's optical DOFA runs use `dofa_optical`. (Upstream `dofa.yaml`
uses all the bands of the dataset, so it also takes the SAR bands.)


## Usage

Copy the `.sh` files into the fork and submit them from there. They are SLURM scripts for our
cluster, so adapt the `#SBATCH` lines, log paths and data paths.

| trained on | tested on | train launchers | test launchers | run list |
|---|---|---|---|---|
| AGBD-Lite | AGBD-Lite test set | `train_runs/` | `test_runs/` | `configs/<regime>.txt` |
| AGBD-Lite | full AGBD test set | (same runs) | `evalbig_runs/` | `configs/<regime>.txt` |
| full AGBD | full AGBD test set | `trainfull_runs/` | `testfull_runs/` | `configs/full_<regime>.txt` |

Each of these folders has one subfolder per regime:

| regime | run.py overrides |
|---|---|
| `frozen/` | none (frozen encoder, trained UPerNet head) |
| `lora/` | `finetune=true lora=default` |
| `mt_lora/` | `dataset=agbdlite-mt finetune=true lora=default` |
| `lora_holdout/` | `dataset=agbd-<cross\|within>-<Region>`, on top of `lora/` |

Every subfolder has a `gen.py` that writes its `.sh` files and prints the `sbatch` commands. Edit
`gen.py` rather than the `.sh` files.

`configs/<regime>.txt` lists the output directories of our trained runs, one per encoder. The test
generators read these lists, so update them if you train your own runs. `configs/lora.txt` has 14
runs: the 11 optical GFMs and the 3 +SAR runs.

Our trained runs are in the data record (`checkpoints/pangaea/`).
`python data/install_record.py <record> --pangaea_dir <fork>` links them into the fork, where the
test launchers find them.

### Example

```bash
REGIME=frozen                          # or lora, mt_lora

python train_runs/$REGIME/gen.py       # submit the printed sbatch commands
# add the new run directories to configs/$REGIME.txt
python test_runs/$REGIME/gen.py        # test on the AGBD-Lite test set

# test on the full AGBD test set (frozen and lora)
bash evalbig_runs/gen_evalbig.sh $REGIME
python evalbig_runs/$REGIME/gen.py
```

AGBD-Lite is downloaded automatically on the first run.


## Full AGBD runs

Full AGBD is not downloaded automatically. The launchers copy it to `$TMPDIR` (see `staging.py`)
together with `biomes_splits_to_name.pkl`, `tiles_per_region.pkl`, `AEF_overlaps.pkl` and
`AGBD-Lite-val.h5`. Validation uses the AGBD-Lite validation set (`eval_lite: True` in `agbd.yaml`),
four times per epoch.

The runs do not finish within the 120 h limit; we use `checkpoint__best.pth`.

In test mode, PANGAEA reloads the training config from `ckpt_dir` and ignores command-line
overrides. The test launchers therefore pass the data path with
`++test_overrides.dataset.root_path_cluster=${TMPDIR}`. They also write the per-sample test
predictions with `AGBD_DUMP_H5`; ours are in the data record (`figure_inputs/binned/`).

### Geographic hold-out runs

- `trainfull_runs/lora_holdout/terramind_tiny_holdout.sh cross`: train and validate without region R.
- `trainfull_runs/lora_holdout/terramind_tiny_holdout.sh within`: train and validate on region R only.
- `testfull_runs/lora_holdout/terramind_tiny_regions.sh general|cross|within`: test on region R.

R is South Asia, Africa or South America (one SLURM array task each). The scripts in `holdout/`
prepare the inputs:
- `compute_lite_holdout_stats.py` writes `AGBD-Lite-continents.npz` (the region of each AGBD-Lite
  sample, used to filter the validation set) and per-region histograms of the training set;
- `make_full_holdout_configs.py` writes the fork's `agbd-{cross,within}-<Region>.yaml` configs,
  with the normalisation statistics of each run's training data.
