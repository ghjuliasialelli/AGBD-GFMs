![image info](header.png)

[![MIT License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![project website](https://img.shields.io/badge/Project%20Website-6cc967 )](https://agbd-gfm.github.io/) [![arXiv](https://img.shields.io/badge/arXiv-2608.04792-b31b1b.svg?style=flat-square)](https://arxiv.org/abs/2608.04792)

This repository contains the code used to create the results presented in the paper "Multi-Modal, Multi-Temporal Geospatial Foundation Models Improve Global Above-Ground Biomass Estimation" ([arXiv:2608.04792](https://arxiv.org/abs/2608.04792), currently under review).
The trained weights, the AGBD-Lite embeddings and the inputs of the paper figures are in the accompanying [data record](#data-record) on the ETH Research Collection. The record will be available once the paper is published.

:email: For all correspondence, contact [Ghjulia Sialelli](mailto:gsialelli@ethz.ch). 




## Installation

We use [uv](https://docs.astral.sh/uv/). `uv.lock` pins the exact versions used for the paper.

```bash
uv sync                    # creates .venv/ (python 3.10.9, torch + cu118)
uv sync --extra extras     # optional: pycurl and pyreadr, which need system libraries
```

Then run commands with `uv run <cmd>`, or activate the environment with `source .venv/bin/activate`.
The `.sh` launchers call `python` directly, so activate the environment before running them.

`environment.yml` (conda) and `requirements.txt` (pip) list the same packages without pinned versions.
Use one of them or uv, not a mix.

Two parts of the code need a separate environment:
- the PANGAEA benchmark, installed from our fork (see `benchmark_pangaea/README.md`);
- `data/tessera/download.py`, which needs `geotessera` (python ≥ 3.11).


## Configuration

All paths are set in [`config.sh`](config.sh), which the shell launchers source and Python reads
through `config.py`. By default, the data is expected under `./data` in this repository (where
`data/install_record.py` puts the [data record](#data-record)). To use other locations, edit
`config.sh` or override any of its variables from the environment, e.g.:

```bash
AGBD_LOCAL_ROOT=/my/data bash model/runs/nico/agbd.sh
```

The `#SBATCH` lines of the launchers are written for our cluster; override them when submitting
(e.g. `sbatch --output=... --gpus=...`). The wandb API key is not stored in `config.sh`: wandb reads it
from `~/.netrc` or `$WANDB_API_KEY`.


## Data

| dataset | where to get it | used by |
|---|---|---|
| AGBD | [`prs-eth/AGBD`](https://huggingface.co/datasets/prs-eth/AGBD) on HuggingFace | runs on full AGBD (`lite="false"`), the full-AGBD TerraMind runs |
| AGBD-Lite | [`prs-eth/AGBD-Lite`](https://huggingface.co/datasets/prs-eth/AGBD-Lite) on HuggingFace, or Zenodo record [`18485030`](https://zenodo.org/records/18485030). The benchmark fork downloads it automatically. | the GFM benchmark, runs on AGBD-Lite (`lite="true"`) |
| AEF (AlphaEarth Foundations) | AGBD-Lite: `embeddings/AEF/` in the [data record](#data-record). Full AGBD: [`source.coop/tge-labs/aef`](https://source.coop/tge-labs/aef), with `data/aef/download.py` and `data/aef/create_patches.py`. | AEF experiments |
| TESSERA | AGBD-Lite: `embeddings/TESSERA/` in the [data record](#data-record), or built with `data/tessera/download.py` from [`geotessera`](https://github.com/ucam-eo/geotessera). | TESSERA experiments |
| ESA CCI Biomass | per-tile rasters (`data/cci/`), set by `CCI_DIR` in `comparison/agbref/comparison.py` | `comparison/agbref/` |
| AGBRef | `figure_inputs/agbref/` in the [data record](#data-record) | `comparison/agbref/`, the AGBRef figures |

The normalisation statistics (`data/patches/*_statistics_*.pkl`) are in the repo. They can be
recomputed with the `compute_statistics.py` scripts under `data/`.

### Data record

**The data record is not available yet: it will be released when the paper is published.**

The data record on the ETH Research Collection holds what is too large for GitHub:
- our trained weights (supervised models and PANGAEA runs);
- the AEF and TESSERA embeddings of AGBD-Lite;
- the pretrained GFM encoder weights used by the benchmark;
- the inputs of the paper figures.

Its `README.md` describes each folder, and `LICENSES/` gives the licence of each file (most are
CC BY 4.0; the Scale-MAE files are non-commercial). The GFM-Swin and RemoteCLIP weights, and our
runs built on them, are not included because their authors state no licence (see
`benchmark_pangaea/ATTRIBUTION.md`).

After downloading the record (or only some folders), `data/install_record.py` checks each file
against `MANIFEST.csv` and links it to where the code expects it (`--copy` to copy instead):

```bash
python data/install_record.py /path/to/record                                       # everything
python data/install_record.py /path/to/record --pangaea_dir /path/to/pangaea-bench  # + the benchmark files
python data/install_record.py /path/to/record --parts figure_inputs                 # only some folders
```

| record folder | installed to (`local` profile) | used by |
|---|---|---|
| `embeddings/AEF/`, `embeddings/TESSERA/` | `data/patches/AEF/`, `data/patches/TESSERA/` | AEF / TESSERA runs on AGBD-Lite |
| `checkpoints/model/<arch>/` | `data/weights/<arch>/` | `model/eval.py` |
| `figure_inputs/` | `data/figure_inputs/` (`AGBD_FIGURE_INPUTS`) | `plotting/` and `comparison/` |
| `encoder_weights/` | `<pangaea_dir>/pretrained_models/` | the GFM benchmark |
| `checkpoints/pangaea/<run_dir>/` | `<pangaea_dir>/<run_dir>/` | the benchmark test launchers |

### Small files included in the repo

| file | content |
|---|---|
| `data/patches/biomes_splits_to_name.pkl` | train/val/test split, as Sentinel-2 tile names (306/67/106) |
| `data/patches/AEF/mapping_lite_to_og.pkl` | AGBD-Lite index → AGBD index (`data/agbd_lite/get_mapping_lite_to_og.py`) |
| `data/cat2vec/` | cat2vec land-cover embeddings, used by the FiLM layers |
| `data/patches/AEF_overlaps.pkl` | AGBD test patches that overlap the AEF training set (dropped with `drop_overlaps="true"`) |
| `data/agbd_lite/tiles_per_region.pkl`, `tile_to_region.pkl`, `tile_to_file.pkl` | tile / region / `.h5` file mappings |
| `data/agbd_lite/indices/` | the indices sampled to build AGBD-Lite, per region |
| `model/eval/wandb_cache/` | training configs of the released checkpoints (see [Evaluation](#evaluation)) |


## Training

Each paper experiment has a launcher script:

```bash
bash model/runs/nico/agbd.sh          # fcn_film on the AGBD features (or: sbatch ...)
bash model/runs/lp-mlp/mlp_aef.sh     # MLP head on AEF embeddings
bash model/runs/upernet/aef.sh        # UPerNet head on AEF embeddings
```

| directory | experiments |
|---|---|
| `model/runs/nico/` | `fcn_film` (`nico_film` in the code) on AGBD features (`agbd*.sh`), AEF (`aef.sh`), AEF + AGBD features (`aef_agbd*.sh`), TESSERA (`tessera_lite.sh`); `_lite` and `_nolatlon` variants |
| `model/runs/lp-mlp/` | linear probe and MLP heads on AEF and TESSERA |
| `model/runs/upernet/` | the UPerNet head of the GFM benchmark on AEF and TESSERA (`model/upernet.py`) |
| `experiments/generalization/train_ablations/` | geographic hold-out and temporal (2019 / 2020) ablations |
| `benchmark_pangaea/` | the GFM benchmark, run from the PANGAEA fork (see below) |

The launchers are generated. To change one, edit its generator and re-run it:

| generator | launchers |
|---|---|
| `model/runs/gen_launchers.py` | 19 training launchers |
| `model/eval/runs/gen.py` | 30 evaluation launchers |
| `experiments/generalization/train_ablations/gen.py` | 15 ablation training launchers |
| `experiments/generalization/eval_ablations/gen.py` | 37 ablation evaluation launchers |
| `benchmark_pangaea/*_runs/<regime>/gen.py` | the PANGAEA launchers |

Exceptions, written by hand: `train_ablations/aef_without_SouthAsia_seeds.sh` and
`eval_ablations/aef_without_SouthAsia_any.sh`.


## Evaluation

```bash
bash model/eval/eval.sh
```

Set `arch` and `config` in `eval.sh`. The run IDs are read from
`model/eval/configs/evaluation_<arch>_<config>.txt`, which list the runs behind each result of the
paper. `model/eval/runs/` and `experiments/generalization/eval_ablations/` have one evaluation
launcher per experiment. The output is an `.h5` file with the per-sample predictions.

The checkpoints only contain weights, so `eval.py` gets each model's configuration from wandb.
With `AGBD_WANDB_LOOKUP=false`, it reads them from `model/eval/wandb_cache/` instead, which
covers all 61 released checkpoints. No wandb account is needed then.


## Figures

With `figure_inputs/` installed, `python plotting/gen_figures.py` renders all paper figures into
`plotting/img/` and exports them to `plotting/manuscript/`. The figure scripts are in
`plotting/helper/`.


## PANGAEA benchmark

The GFM benchmark runs in the [PANGAEA](https://github.com/VMarsocci/pangaea-bench) framework.
`benchmark_pangaea/` only holds the launchers. The dataset classes and encoder code are in our fork,
[`ghjuliasialelli/pangaea-bench`](https://github.com/ghjuliasialelli/pangaea-bench) (branch
`agbd-release`, commit `b2f39b2`). See `benchmark_pangaea/README.md`.

`model/pangaea_decoders/` contains a copy of PANGAEA's UPerNet decoder, used by `--arch upernet`.


## Repository structure

```
AGBD-GFMs/
├── config.sh, config.py        # paths (see Configuration)
├── pyproject.toml, uv.lock     # environment
├── data/
│   ├── install_record.py       # installs the data record
│   ├── patches/                # dataset directory of the `local` profile: splits, statistics, AEF/, TESSERA/
│   ├── agbd_lite/              # construction of AGBD-Lite and AGBD-MT Lite; HF dataset card in hf/
│   ├── aef/                    # AEF download and patch creation
│   ├── tessera/                # TESSERA download and statistics
│   ├── cci/                    # ESA CCI Biomass download and processing
│   ├── cat2vec/                # land-cover embeddings
│   └── common/                 # helpers shared by the embedding scripts
├── model/
│   ├── train.py, eval.py, dataset.py, models.py
│   ├── nico_net_film.py        # fcn_film
│   ├── lp.py, mlp.py           # linear probe and MLP heads
│   ├── upernet.py, pangaea_decoders/
│   ├── inference_*.py          # prediction maps
│   ├── runs/                   # training launchers
│   └── eval/                   # eval.sh, configs/, runs/, wandb_cache/
├── experiments/generalization/ # geographic and temporal ablations
├── benchmark_pangaea/          # PANGAEA launchers
├── comparison/
│   ├── agbref/                 # comparison with AGBRef and ESA CCI Biomass
│   └── maps/                   # ESA CCI crops for the map figure
├── plotting/
│   ├── gen_figures.py
│   ├── helper/                 # one script per figure
│   └── img/                    # rendered figures
├── technical_details/          # supplementary material
└── tools/check_flags.py        # checks the launcher flags against the parser
```


## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)), except
`model/pangaea_decoders/`, which comes from PANGAEA and is under GPL-3.0. The PANGAEA fork is also
GPL-3.0. The files of the data record have their own licences (see the record's `LICENSES/`).


## Citation

If you use this code, please cite:

```bibtex
@misc{sialelli2026gfmagb,
  doi       = {10.48550/ARXIV.2608.04792},
  url       = {https://arxiv.org/abs/2608.04792},
  author    = {Sialelli, Ghjulia and Scheibenreif, Linus and Wegner, Jan Dirk and Schindler, Konrad},
  title     = {Multi-Modal, Multi-Temporal Geospatial Foundation Models Improve Global Above-Ground Biomass Estimation},
  publisher = {arXiv},
  year      = {2026}
}
```
