"""

AEF -> AGB inference for the deployment of a model trained on AEF embeddings (dense maps, one original
AEF file at a time). Ported from GlobalMap's inference_aef.py; see deployment/README.md for what changed
and why. The paper's own inference (model/inference_aef.py) is left untouched.

Launch: deployment/runs/nz_aef.sh (Euler job), or directly with --input_files.

"""

#######################################################################################################################
# Imports

import time
import json
from concurrent.futures import ThreadPoolExecutor
_T0 = time.time()        # process start (before the heavy imports): STARTUP lines report time since here
from os.path import join, isdir, isfile, dirname, abspath
import os, sys, pickle, argparse, hashlib, subprocess

# Imports must resolve to deployment/, never to model/ (which has older versions of the same module
# names). deployment/ goes first on the path; the repo root is appended for config.py only. The
# module files are asserted after the imports below.
DEPLOY_DIR = dirname(abspath(__file__))
REPO_DIR = dirname(DEPLOY_DIR)
sys.path = [DEPLOY_DIR] + [p for p in sys.path if abspath(p or '.') != DEPLOY_DIR] + [REPO_DIR]
from config import get_paths, WANDB_ENTITY
import torch
import numpy as np
import rasterio as rs
from torch import set_float32_matmul_precision
from models import Net, long_skip_applied
from wrapper import Model
from torch import set_float32_matmul_precision
import wandb
from inference_helper import *
from dataset import normalize_bands, normalize_data, encode_lc, one_hot_encode, embed_lc, get_doy, get_topology, NODATAVALS
import warnings
from parser import str2bool
from datetime import timedelta, datetime
import pandas as pd
from inference_residuals import init_args_dataset
from inference_ds import InferenceDataset_v3, InferenceDatasetWindowed, MultiFileWindowed
from pred_writer import AsyncWriter
from torch.utils.data import DataLoader
from pathlib import Path
import models as _m, wrapper as _w, dataset as _d, inference_ds as _ids, nico_net_film as _nf, pred_writer as _pw, inference_residuals as _ir
for _mod in (_m, _w, _d, _ids, _nf, _pw, _ir):
    assert dirname(abspath(_mod.__file__)) == DEPLOY_DIR, f'{_mod.__name__} imported from {_mod.__file__}, not from {DEPLOY_DIR}'

# Silencing specific warnings
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning, message="Degrees of freedom <= 0 for slice")

import torch._dynamo
torch._dynamo.config.suppress_errors = True

#######################################################################################################################
# Helper functions 

def inf_parser():
    """ 
    Main function. Returns an `ArgumentParser()` object containing the command-line arguments.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type = str, required = True, help = 'Path to the dataset')
    parser.add_argument('--year', type = int, required = True, help = 'Year to do inference on.')
    parser.add_argument('--models', type = str, nargs = '+', required = True, help = 'Model names')
    parser.add_argument('--arch', type = str, required = True, help = 'Architecture of the model')
    parser.add_argument('--entity', type = str, default = WANDB_ENTITY, help = 'wandb entity for the model.')
    parser.add_argument('--saving_dir', type = str, help = 'Directory in which to save the plots.')
    parser.add_argument("--tile_name", required = True, type = str, help = 'Tile on which to run the prediction.')
    parser.add_argument("--method", required = True, type = str, help = 'Method used for the composites.')
    parser.add_argument("--batch_size", type = int, default = 2, help = 'Batch size for the dataloader.')
    parser.add_argument("--patch_size", nargs = 2, type = int, default = [-1, -1], help = "Tile size (height, width) in px. -1 = auto: with --windowed and a file stored in square blocks (>= 256 px), block + 2 * pred_crop, so every tile core is one file block; else 512.")
    parser.add_argument("--windowed", type = str2bool, default = 'true', help = "Read and decode each tile from the GeoTIFF on its own (memory ~ batch x workers x tile) instead of loading the whole raster. Required for Sentinel-2-sized tiles; identical predictions.")
    parser.add_argument("--input_files", nargs = '*', default = None, help = "AEF GeoTIFFs to predict (absolute, or relative to the AEF directory). Default: every AGBRef plot <id>/<id>.tiff in the AEF directory.")
    parser.add_argument("--num_workers", type = int, default = -1, help = "DataLoader workers; -1 = SLURM_CPUS_PER_TASK (or 8). Inference is GPU-bound: 2-4 windowed workers keep up and use far less RAM than 8.")
    parser.add_argument("--film_member", type = int, default = -1, help = "FiLM-ensemble checkpoints: -1 = average all members; k = run member k only (one forward pass per tile).")
    parser.add_argument("--uint16_scale", type = float, default = 10.0, help = "--dtype uint16: stored value = round(AGB * scale) (10 -> 0.1 Mg/ha steps, max 6553.4 Mg/ha); the scale is written to the GeoTIFF band metadata. Nodata = 65535.")
    parser.add_argument("--precision", type = str, default = 'tf32', choices = ['fp32', 'tf32', 'fp16'], help = "fp32: strict; tf32: TF32 matmuls/convs (previous default); fp16: autocast + channels_last (~2x faster; batches with non-finite output are recomputed in fp32).")
    parser.add_argument("--compile", type = str2bool, default = 'false', help = "torch.compile the model once per job (~1 min); with --precision fp16 ~3.9x faster than tf32 on a 3090. Batches are padded to --batch_size so the compiled graph is reused.")
    parser.add_argument("--compile_mode", type = str, default = 'default', choices = ['default', 'max-autotune-no-cudagraphs'], help = "torch.compile mode. 'default': ~18 s cold compile; max-autotune: ~45 s alone (3-5 min with several jobs compiling at once) for ~10% faster batches.")
    parser.add_argument("--config_cache", type = str, default = join(DEPLOY_DIR, 'configs', 'wandb_configs.json'), help = "JSON file caching the W&B run configs ({project}/{run name} -> config), read instead of the W&B API. Default: deployment/configs/wandb_configs.json, extracted from model/eval/wandb_cache/nico_film.json (identical to GlobalMap's cache: 127 keys, 0 differences). A model missing from it is fetched from W&B and appended.")
    parser.add_argument("--stub_inputs", type = str, default = None, help = "Job mode: after a file is predicted, write a 1-band stub of its input (band 1 + CRS/transform: all the audit needs) to this directory, then DELETE the input. Bounds node-local disk use together with fetch_aef.py --max_ahead.")
    parser.add_argument("--gpu_decode", type = str2bool, default = 'true', help = "--windowed only: workers pass raw int8 tiles and the lookup-table decode runs on the GPU (identical values; 4x less to transfer, much less CPU per tile).")
    parser.add_argument("--wait_for_inputs", type = int, default = 0, help = "Seconds to wait for each --input_files file to appear (a concurrent download writes them); 0 = they must exist already.")
    parser.add_argument("--pipeline", type = str2bool, default = 'true', help = "--windowed only: one DataLoader for all files (workers persist and run ahead into the next file) instead of one per file. Same tiles and maths; the GPU no longer waits for each file's first batch.")
    parser.add_argument("--skip_nodata", type = str2bool, default = 'true', help = "--windowed only: skip tiles whose core has no valid AEF pixel (ocean, outside the UTM zone); they come out as nodata.")
    parser.add_argument("--gdal_cache_mb", type = int, default = 1024, help = "GDAL block cache per DataLoader worker (--windowed), so a tile's margins reuse blocks its neighbour already decompressed.")
    parser.add_argument("--pred_crop", nargs = 4, type = int, default = [-1, -1, -1, -1], help = "Context margin (px) added around each tile's core, i.e. half the overlap between neighbouring tiles (off_ht, off_wl, off_hb, off_wr; all equal). -1 = auto: the models' receptive-field half-width, (RF - 1) // 2, so every pixel is predicted from real context instead of model padding.")
    parser.add_argument("--masking", type = str2bool, default = 'false', help = 'Whether to mask the input.')
    parser.add_argument('--dtype', type = str, default = 'float32', help = 'Data type to save the predictions.')
    parser.add_argument("--mode", type = str2bool, default = 'false', help = 'Whether to use mode for biome embedding.')
    parser.add_argument("--std", type = str2bool, default = 'true', help = 'Whether to compute and save the STDs in case of ensembling.')
    parser.add_argument("--factor", type = float, default = 5, help = 'Factor for the Gaussian weights (--stitch gaussian only).')
    parser.add_argument("--stitch", type = str, default = 'crop', choices = ['crop', 'gaussian'], help = "How overlapping tiles are combined: 'crop' keeps each tile's core only (exact when pred_crop >= receptive-field half-width); 'gaussian' blends whole tiles with Gaussian weights.")
    parser.add_argument('--project', type = str, default = 'nico_film', help = 'wandb project the models were logged to (the paper\'s runs: the arch name).')
    parser.add_argument('--aef_nodata_input', type = str, default = 'as_data', choices = ['as_data', 'zero'], help = "What the model is fed for AEF nodata (-128) INPUT pixels; must mirror how the model was trained. 'as_data': -128 is decoded like any int8 value (-> -0.0039, then normalised to about -10), as the training dataset.py did until 2026-06-11 (its nodata mask compared against the whole NODATAVALS dict, a no-op); this is the convention of every paper model, 59620113-1 included (checkpoint 2026-03-25). 'zero': nodata -> 0 after normalisation, as GlobalMap's fixed dataset.py; only for models trained after that fix. Output masking (--masking) is unaffected either way.")
    parser.add_argument('--ckpt_dir', type = str, default = None, help = "Directory holding the <name>_best.ckpt files. Defaults to each run's config['model_path'].")
    parser.add_argument('--neighbours', type = str, default = None, help = "--windowed only: JSON {AEF file stem: {'dr,dc': path}} of each file's adjacent files on the same grid (dr = -1 north, dc = -1 west; written by tools/build_manifest.py from the full AEF index). Tile margins outside a file are then read from its neighbour instead of mirrored, so file edges are predicted from real context. Paths may be s3:// (read remotely, only the edge blocks) or local. Default: none (mirror at every file edge, GlobalMap's behaviour).")
    parser.add_argument('--neighbour_dir', type = str, default = None, help = "With --neighbours: use <neighbour_dir>/<basename> instead of the listed path when that file exists (local copies; tests).")
    args = parser.parse_args()

    return args, args.year, args.dataset_path, args.models, args.arch, args.saving_dir, args.tile_name, args.method, args.patch_size, args.pred_crop, args.masking, args.entity, args.dtype, args.mode, args.std, args.batch_size, args.factor, args.project, args.ckpt_dir


def north_up_transform(t, height):
    """Affine of the vertically flipped (north-up) version of a south-up raster: same ground, e < 0."""
    from affine import Affine
    assert t.e > 0, f"not south-up: {t}"
    return Affine(t.a, t.b, t.c, t.d, -t.e, t.f + t.e * height)


def aef_lookup_table(norm_values, n_channels = 64, nodata_input = 'as_data'):
    """
    (n_channels, 256) float32 table: entry [c, v + 128] is the model input for int8 value v in
    channel c. AEF embeddings are int8, so the whole decode (((v / 127.5) ** 2 * sign(v) + 1) / 2)
    and the per-channel mean_std normalisation only ever see 256 values per channel. Built with
    exactly the operations and dtypes of the float32 decode + normalize_data + float32 cast.

    nodata_input (see --aef_nodata_input): 'as_data' decodes -128 like any other value, mirroring the
    no-op nodata mask the paper models were trained with (and model/inference_aef.py); 'zero' maps it
    to 0 before normalisation, which normalize_data(nodata_value = 0) keeps at 0 (GlobalMap, fixed
    dataset.py). Only the -128 row differs between the two.
    """
    assert nodata_input in ('as_data', 'zero'), nodata_input
    v = np.arange(-128, 128, dtype = np.float32)[:, None].repeat(n_channels, axis = 1)   # (256, C)
    t = (((v / 127.5) ** 2) * np.sign(v) + 1) / 2
    if nodata_input == 'zero': t = np.where(v == NODATAVALS['AEF'], 0, t)
    t = normalize_data(t, norm_values, 'mean_std', 0, False).astype(np.float32)
    return np.ascontiguousarray(t.T)                                                     # (C, 256)


def decode_aef(raw, lut):
    """
    int8 (C, H, W) AEF embeddings, band-first as rasterio reads them -> float32 (H, W, C) model input.
    Decodes one contiguous band at a time through the lookup table (no full-size temporaries;
    the uint8 view XOR 0x80 maps v in [-128, 127] to v + 128) and returns a channels-last VIEW,
    without copying: the tiling copies each tile out of it anyway.
    """
    idx = raw.view(np.uint8) ^ np.uint8(0x80)
    out = np.empty(raw.shape, dtype = np.float32)
    for c in range(raw.shape[0]):
        out[c] = lut[c][idx[c]]
    return out.transpose(1, 2, 0)


def load_input(paths, file_name, norm_values, masking = False, nodata_input = 'as_data'):
    """ 
    Reads the input tile specified in tile_name, as well as the corresponding encoded geographical coordinates,
    and normalize the input.

    Args:
    - paths: dict, paths to the dataset
    - file_name: str, the name of the file containing the AEF embeddings
    - norm_values: dict, normalization values for the bands
    - masking: bool, whether to apply masking to the input data

    Returns:
    - data: list, the input data for the model
    - mask: np.ndarray, the mask for the input data
    - meta: dict, metadata for the input data
    """
    
    start_time = time.time()
    print('Loading input...')

    # Load the AEF embeddings ------------------------------------------------------------------------------------
    with rs.open(join(paths['aef'], f'{file_name}.tiff')) as src:
        # Read the full extent. This used to read Window(0, 0, 1024, 1024), which silently
        # dropped the bottom rows / right columns of every AGBRef plot (all 780 local plot
        # tiffs are 1307-1425 px tall), while the output kept a valid georeference.
        raw = src.read()                                   # int8 (64, H, W), band-first; decoded below
        meta = src.meta
        if src.transform.e > 0:                            # S3 AEF files are south-up: feed + write north-up
            raw, meta = raw[:, ::-1, :], {**meta, 'transform': north_up_transform(src.transform, src.height)}
        assert raw.dtype == np.int8, f"expected int8 AEF embeddings, got {raw.dtype}"
        assert (raw.shape[1], raw.shape[2]) == (src.height, src.width)

    # Get the mask -----------------------------------------------------------------------------------------------
    if masking: mask = (raw[0] == NODATAVALS['AEF'])
    else: mask = None

    # Decode + normalize the AEF embeddings with a lookup table (see aef_lookup_table): identical
    # to the int8 -> [0,1] transform + mean_std normalisation of dataset.py, ~5x faster, no
    # full-size float temporaries.
    data = decode_aef(raw, aef_lookup_table(norm_values, raw.shape[0], nodata_input))     # (H, W, 64) float32 view

    print('done!')
    end_time = time.time()
    print(f'Loading input took {end_time - start_time} seconds.')

    return data, mask, meta


def head_outputs(preds, n_quantiles = 0):
    """
    Select the output channels to map from the raw (B, C, H, W) network output.
    Channel 0 is always the point estimate (AGB). For a quantile model (1 mean head + K
    quantile heads), channels 1..K are sorted per pixel, as in training (loss.QuantileLoss
    with sort = True): the raw channels are only ordered after this rearrangement.

    Returns: (B, 1 + n_quantiles, H, W)
    """
    if n_quantiles == 0: return preds[:, :1]
    assert preds.shape[1] == 1 + n_quantiles, f"Expected {1 + n_quantiles} output channels, got {preds.shape[1]}."
    return torch.cat([preds[:, :1], torch.sort(preds[:, 1:], dim = 1).values], dim = 1)


def predict_patch(model, patch, device, biome_emb, film = False, n_quantiles = 0):
    """
    Predict patch for AGBD.

    Args:
    - model: (torch.nn.Module) the model to use for prediction
    - patch: (np.ndarray) the patch to predict
    - device: (torch.device) the device on which to perform inference
    - biome_emb: (torch.Tensor) the biome embedding to use for prediction, if applicable
    - film: (bool) whether to use film mode for prediction
    - n_quantiles: (int) number of quantile heads after the mean head (0 for a plain model)
    Returns:
    - preds: (np.ndarray) the predicted AGBD patch, (batch, 1 + n_quantiles, height, width)
    """

    # Transform the input patch for prediction
    if len(patch.shape) == 3: # (height, width, features)
        patch = torch.unsqueeze(torch.permute(patch, [2,0,1]), 0).to(device) # to (1, features, height, width)
        if film : biome_emb = torch.tensor(np.expand_dims(biome_emb, axis = 0)).to(device)
    elif len(patch.shape) == 4: # (batch, height, width, features)
        patch = torch.permute(patch, [0, 3, 1, 2]).to(device) # to (batch, features, height, width)
        if film : biome_emb = biome_emb.to(device)
    else: raise ValueError('The patch should have either 3 or 4 dimensions.')

    with torch.no_grad():
        preds = model.model((patch, biome_emb)) if film else model.model(patch)
    return head_outputs(preds, n_quantiles).cpu().numpy()


def tree_pss_gb(pid = None):
    """Proportional set size (GB) of a process and all its descendants (e.g. DataLoader workers).
    PSS splits shared pages between the processes sharing them, so forked workers are not
    double-counted as they are by RSS (and by SLURM's MaxRSS)."""
    tot, stack = 0, [pid or os.getpid()]
    while stack:
        p = stack.pop()
        try:
            with open(f"/proc/{p}/smaps_rollup") as f:
                for line in f:
                    if line.startswith("Pss:"): tot += int(line.split()[1]) * 1024; break
            with open(f"/proc/{p}/task/{p}/children") as f: stack += [int(c) for c in f.read().split()]
        except OSError: pass
    return tot / 1e9


def collate_tiles(batch):
    """
    Batch the InferenceDataset_v3 items. The input tiles are always patch_size (mirror-padded at
    the image border), so they stack; the placement info differs in size for tiles cropped at the
    border, which the default collate cannot stack (batch_size > 1 used to crash), so it stays
    per-sample: (row0, row1, col0, col1) in the mosaic, the crop (v1, v2, h1, h2) of the
    prediction, and the Gaussian weights of that crop.
    """
    patch = torch.stack([torch.as_tensor(b[0]) for b in batch])
    biome_emb = torch.stack([torch.as_tensor(b[1]) for b in batch])
    place, crops, weights = [], [], []
    for _, _, (rows, cols), w, crop in batch:
        place.append((int(rows[0, 0]), int(rows[-1, 0]) + 1, int(cols[0, 0]), int(cols[0, -1]) + 1))
        crops.append(tuple(int(c) for c in crop))
        weights.append(torch.as_tensor(w))
    return patch, biome_emb, place, crops, weights


def collate_tiles_multi(batch):
    """collate_tiles for MultiFileWindowed items (an InferenceDatasetWindowed item + the file index)."""
    out = collate_tiles([b[:5] for b in batch])
    return out + ([b[5] for b in batch],)


def forward_batch(patch, biome_emb, models, device, acc_device, full_batch, film, film_ensemble, n_members, members,
                  lut, precision, channels_last, n_quantiles, stats):
    """
    Decode one batch (raw int8 tiles: lookup table on the GPU), move it to the device once, run every
    model on it and return one (n_real, 1 + n_quantiles, P, P) float32 tensor per model, on acc_device.
    Short batches are padded to full_batch (a compiled graph is then reused, not rebuilt); fp16 outputs
    that are not finite are recomputed in fp32 (counted in stats['fp32_fallbacks']).
    """
    # Move the batch once: (B, H, W, F) -> (B, F, H, W)
    if patch.dtype == torch.int8:                  # raw AEF tiles: decode on the GPU with the lookup table
        assert lut is not None, "raw int8 tiles need the lookup table (lut = aef_lookup_table(...))"
        if not hasattr(forward_batch, '_lut') or forward_batch._lut[0] is not lut:
            t = torch.as_tensor(lut, device = device)                        # (C, 256) float32
            forward_batch._lut = (lut, t.reshape(-1), torch.arange(t.shape[0], device = device, dtype = torch.int32) * 256)
        _, lut_flat, ch_off = forward_batch._lut
        x8 = patch.to(device, non_blocking = True).permute(0, 3, 1, 2)       # (B, C, H, W) int8
        idx = (x8.to(torch.int32) + 128) + ch_off.view(1, -1, 1, 1)         # flat index c * 256 + (v + 128)
        x = lut_flat.index_select(0, idx.reshape(-1)).view(idx.shape).contiguous()
        del idx, x8
    else:
        x = patch.to(device).permute(0, 3, 1, 2).contiguous()
    if film and not film_ensemble: biome_emb = biome_emb.to(device)

    # pad a short (last) batch to the full batch size: a compiled graph is then reused, not rebuilt
    n_real = x.shape[0]
    full = full_batch or n_real
    if n_real < full:
        x = torch.cat([x, x.new_zeros((full - n_real,) + tuple(x.shape[1:]))])
        if film and not film_ensemble: biome_emb = torch.cat([biome_emb, biome_emb[-1:].expand(full - n_real, *biome_emb.shape[1:])])
    if channels_last: x = x.contiguous(memory_format = torch.channels_last)

    outs = []
    for model_dim, model in enumerate(models):
        def run(net, use_fp16):
            if film_ensemble:
                member = torch.zeros(x.shape[0], n_members, device = device)
                member[:, model_dim if members is None else members[model_dim]] = 1.0
                inp = (x, member)
            elif film: inp = (x, biome_emb)
            else: inp = x
            with torch.autocast('cuda', dtype = torch.float16, enabled = use_fp16 and device.type == 'cuda'):
                return net(inp)
        preds = run(model.model, precision == 'fp16')
        if isinstance(preds, tuple): preds = preds[0]
        preds = preds.float()
        if precision == 'fp16' and not torch.isfinite(preds[:n_real]).all():   # fp16 overflow -> redo in fp32
            stats['fp32_fallbacks'] += 1
            preds = run(getattr(model, '_eager', model.model), False)
            if isinstance(preds, tuple): preds = preds[0]
            preds = preds.float()
        outs.append(head_outputs(preds[:n_real], n_quantiles).float().to(acc_device))
    return outs


def efficient_predict_tile_v3(dataloader, models, device, pred_height, pred_width, film = False, film_ensemble = False, n_members = None, n_quantiles = 0, max_acc_gb = 4.0, members = None, lut = None, precision = 'tf32', compiled = False, as_tensor = False):
    """
    Predict the AGBD of a tile with a list of models: Gaussian-weighted average of the
    overlapping patches (the tile is mirror-padded at its border by the dataset).

    Each batch is moved to the device once and shared by all models; predictions are weighted
    and accumulated in float32 on the device (or on the CPU if the accumulator would exceed
    max_acc_gb), and copied back once at the end. The dataloader must use collate_fn = collate_tiles.

    Args:
    - dataloader: (torch.utils.data.DataLoader) the dataloader to use for prediction
    - models: (list) the models to use for prediction
    - device: (torch.device) the device on which to perform inference
    - pred_height, pred_width: (int) size of the predicted tile
    - n_quantiles: (int) number of quantile heads after the mean head (0 for a plain model)
    - as_tensor: return the torch tensor where it was accumulated (no copy to the CPU)

    Returns:
    - predictions: (np.ndarray, float32) (n_models, 1 + n_quantiles, height, width); channel 0 is
      AGB, channels 1.. the sorted quantiles (a weighted average of sorted vectors stays sorted).
      NaN where no patch contributed.
    """

    print('Starting prediction...')
    n_channels = 1 + n_quantiles
    acc_bytes = 4 * pred_height * pred_width * (len(models) * n_channels + 1)
    acc_device = device if acc_bytes / 1e9 <= max_acc_gb else torch.device('cpu')
    summed = torch.zeros((len(models), n_channels, pred_height, pred_width), dtype = torch.float32, device = acc_device)
    sum_weights = torch.zeros((pred_height, pred_width), dtype = torch.float32, device = acc_device)

    # Instrumentation (efficient_predict_tile_v3.last_stats): time the GPU waited for the next batch
    # (data loading/decoding) vs time spent in the forward pass + accumulation (synchronised), and the
    # peak PSS of this process and its workers, sampled every ~5 s.
    stats = dict(data_wait_s = 0.0, gpu_s = 0.0, batches = 0, peak_pss_gb = 0.0, fp32_fallbacks = 0)
    channels_last = precision in ('fp16',) or compiled
    sync = (lambda: torch.cuda.synchronize()) if device.type == 'cuda' else (lambda: None)
    t_last_sample = 0.0
    t_ready = time.time()
    with torch.inference_mode():
        for patch, biome_emb, place, crops, weights in dataloader:
            t_got = time.time(); stats['data_wait_s'] += t_got - t_ready; stats['batches'] += 1
            if t_got - t_last_sample > 5:
                stats['peak_pss_gb'] = max(stats['peak_pss_gb'], tree_pss_gb()); t_last_sample = t_got

            # Weights are the same for every model: accumulate them once per sample
            weights = [w.to(acc_device) for w in weights]
            for (r0, r1, c0, c1), w in zip(place, weights):
                sum_weights[r0 : r1, c0 : c1] += w

            outs = forward_batch(patch, biome_emb, models, device, acc_device, getattr(dataloader, 'batch_size', None),
                                 film, film_ensemble, n_members, members, lut, precision, channels_last, n_quantiles, stats)
            for model_dim, preds in enumerate(outs):
                for i, ((r0, r1, c0, c1), (v1, v2, h1, h2), w) in enumerate(zip(place, crops, weights)):
                    summed[model_dim, :, r0 : r1, c0 : c1] += preds[i, :, v1 : v2, h1 : h2] * w
            sync(); t_ready = time.time(); stats['gpu_s'] += t_ready - t_got

    n_uncovered = int((sum_weights == 0).sum())
    if n_uncovered: print(f"{n_uncovered} px ({n_uncovered / sum_weights.numel():.1%}) not covered by any predicted tile -> NaN (nodata); expected where tiles were skipped as nodata.")
    predictions = torch.where(sum_weights > 0, summed / torch.clamp(sum_weights, min = torch.finfo(torch.float32).tiny),
                              torch.tensor(float('nan'), device = acc_device))
    stats['peak_pss_gb'] = max(stats['peak_pss_gb'], tree_pss_gb())
    efficient_predict_tile_v3.last_stats = stats
    print('done!')
    return predictions if as_tensor else predictions.cpu().numpy()


def finalize_bands(pred, n_models, quantiles, dtype, uint16_scale, std, pred_mask = None):
    """
    Ensemble statistics, scaling, nodata and masking on pred's device (the GPU in practice): the former
    numpy post-processing, op for op, so only the final bands are copied to the CPU (2 x 8,192^2 int32
    instead of n_models x 8,192^2 float32), and it takes milliseconds instead of seconds.

    - pred: (n_models, 1 + n_quantiles, H, W) float32 tensor, NaN where no tile contributed.
    - pred_mask: (H, W) bool numpy array, True = output nodata (AEF nodata), or None.
    Returns (bands, np_dtype, nodata); bands = [(2-D numpy array, description)], AGB first, then STD
    (ensemble spread, if n_models > 1 and std), then one band per quantile level.
    """
    n_quantiles = len(quantiles)
    nan = torch.tensor(float('nan'), device = pred.device)
    # nanmean / nanstd (ddof 0) over the models, as numpy does
    avg = torch.nanmean(pred[:, 0], dim = 0)
    sd = torch.sqrt(torch.nanmean((pred[:, 0] - avg) ** 2, dim = 0)) if n_models > 1 else None
    qs = torch.nanmean(pred[:, 1:], dim = 0) if n_quantiles else None    # quantile averaging, level by level

    if dtype == 'uint16':
        # Scaled integers: round(AGB * scale) (round half to even, like np.round), clipped below the
        # nodata value; NaN -> nodata below.
        np_dtype, nodata = np.uint16, 65535
        to_u16 = lambda a: torch.where(torch.isfinite(a), torch.clamp(torch.round(torch.clamp(a, min = 0) * uint16_scale), 0, 65534), nan)
        avg = to_u16(avg)
        if sd is not None: sd = to_u16(sd)
        if qs is not None: qs = to_u16(qs)
    elif dtype == 'float32':
        np_dtype, nodata = np.float32, -9999.0
    else: raise Exception('Invalid dtype.')

    avg = torch.where(avg < 0, torch.zeros_like(avg), avg)
    avg = torch.where(torch.isfinite(avg), avg, torch.full_like(avg, nodata))
    if sd is not None: sd = torch.where(torch.isfinite(sd), sd, torch.full_like(sd, nodata))
    if qs is not None:
        # Labels lie in [0, 500), so a true quantile does too: clipping is monotone and keeps the
        # levels ordered. NaN (no prediction) -> nodata.
        invalid = ~torch.isfinite(qs)
        qs = torch.clamp(qs, 0, 500 * (uint16_scale if dtype == 'uint16' else 1))
        qs = torch.where(invalid, torch.full_like(qs, nodata), qs)
    if pred_mask is not None:
        m = torch.as_tensor(np.ascontiguousarray(pred_mask), device = pred.device)
        avg = torch.where(m, torch.full_like(avg, nodata), avg)
        if sd is not None: sd = torch.where(m, torch.full_like(sd, nodata), sd)
        if qs is not None: qs = torch.where(m, torch.full_like(qs, nodata), qs)

    def to_np(a):     # integral values in [0, 65535] -> exact through int32
        return a.to(torch.int32).cpu().numpy().astype(np_dtype) if dtype == 'uint16' else a.cpu().numpy().astype(np_dtype)
    bands = [(to_np(avg), 'AGB')]
    if sd is not None and std: bands.append((to_np(sd), 'STD'))
    for k, tau in enumerate(quantiles): bands.append((to_np(qs[k]), f'Q{tau:g}'))
    return bands, np_dtype, nodata

def get_mapping(api, project, names = None) :
    """
    Map W&B run names to run ids and to checkpoint dirs (config['model_path']).

    Args:
    - api (wandb.Api): the wandb API
    - project (str): the wandb project (train.py logs to --wandb_project, or to the arch name by default)
    - names (list or None): only look up these run names (server-side filter on display_name),
      instead of paging through every run of the project.

    Raises if a requested name matches several runs: the old full scan silently kept the last one.
    """
    filters = {"display_name": {"$in": list(names)}} if names else None
    runs = api.runs(f"{WANDB_ENTITY}/{project}", filters = filters)
    run_mapping, run_ckpt, seen = {}, {}, {}

    for run in runs:
        seen.setdefault(run.name, []).append(run.id)
        try:
            run_mapping[run.name] = run.path[-1]
            run_ckpt[run.name] = run.config['model_path']
        except: continue

    dups = {n: ids for n, ids in seen.items() if len(ids) > 1 and (names is None or n in names)}
    if dups: raise ValueError(f"Ambiguous W&B run names in {project} (name: run ids): {dups}")
    return run_mapping, run_ckpt

def load_embeddings(cfg, dataset_path, lite):
    if (cfg.get('lc', False) and cfg.get('ft_cat2vec', False)) or (cfg.get('film', False) and cfg.get('emb_cat2vec', False)) :
        embeddings = pd.read_csv(join(dataset_path['embeddings'], f"embeddings_train{'_lite' if lite else ''}.csv"))
        embeddings = dict([(v,np.array([a,b,c,d,e])) for v, a,b,c,d,e in zip(embeddings.mapping, embeddings.dim0, embeddings.dim1, embeddings.dim2, embeddings.dim3, embeddings.dim4)])
    else: embeddings = None

#######################################################################################################################
# Inference class definition

class Inference:
    """ 
    An `Inference` object loads a PyTorch model and performs AGBD inference at the Sentinel-2 tile level.
    """

    def __init__(self, arch, model_name, ckpt_path, args, device):
        """
        Initialization method.

        Args:
        - arch (str) : the architecture of the model
        - model_name (str) : the wandb name of the model
        - ckpt_path (str) : path to the <name>_best.ckpt checkpoint
        - args (argparse.Namespace) : the run's training config
        - device (torch.device) : the device on which to perform

        Returns:
        - None
        """

        self.arch = arch
        self.model_name = model_name
        self.ckpt_path = ckpt_path
        self.args = args     
        self.device = device
        self.load_model()
    
    def load_model(self):
        """ 
        Loads the network, setting self.model. Built exactly as in train.py, and loaded from the
        Lightning checkpoint's `model.*` keys only (loss buffers, FDS statistics, etc. are not
        part of the network), with strict key matching so a config/checkpoint mismatch fails.
        """

        a = self.args
        model = Net(model_name = self.arch, in_features = a.in_features, num_outputs = a.num_outputs,
                    patch_size = a.patch_size, device = self.device,
                    num_sepconv_blocks = a.num_sepconv_blocks, num_sepconv_filters = a.num_sepconv_filters,
                    long_skip = long_skip_applied(a, self.arch), padding_mode = a.padding_mode, returns = a.returns,
                    predict = getattr(a, 'predict', 'agbd'),
                    # a.patch_size here is the TRAINING patch size (the W&B run config overwrote args;
                    # the inference tile size was read before that). rf_matches_patch sizes the
                    # receptive field from it, so this must stay the training value.
                    rf_matches_patch = getattr(a, 'rf_matches_patch', False),
                    # FiLM (nico_film) only; ignored by the other architectures
                    emb_dim = getattr(a, 'emb_dim', 0) or 0, biome_dim = getattr(a, 'biome_dim', 128),
                    only_entry = getattr(a, 'only_entry', False), linear_emb = getattr(a, 'linear_emb', False))

        if not isfile(self.ckpt_path): raise FileNotFoundError(f'Checkpoint not found for {self.model_name}: {self.ckpt_path}')
        state_dict = torch.load(self.ckpt_path, map_location = torch.device(self.device), weights_only = True)['state_dict']
        state_dict = {k[len('model.'):]: v for k, v in state_dict.items() if k.startswith('model.')}
        model.load_state_dict(state_dict, strict = True)
        model.to(self.device)
        model.eval()
        print(f'Loaded {self.model_name} from {self.ckpt_path}')
        self.model = model


def aef_stats_file(cfg):
    """
    Name of the AEF normalisation-statistics file a run was TRAINED with, from its saved config
    (dict). Mirrors dataset.py (GEDIDataset, AEF branch) exactly: lite -> 2020 lite stats; a stats
    hold-out region -> the regional 2019-2020 file; else AEF_statistics_<years>_global.pkl with
    <years> from years_stats, trained_years (temporal ablation) or years. Inference must normalise
    with the same numbers, so never load a generic file instead.
    """
    get = lambda k, d = None: (None if cfg.get(k, d) == 'None' else cfg.get(k, d))
    if not cfg or get('years') is None:
        raise ValueError("Run config has no 'years' (empty W&B config: the run crashed before logging it?); "
                         "cannot tell which AEF statistics it was trained with.")
    if get('lite', False): return "AEF_statistics_2020_global_lite.pkl"
    region = get('stats_hold_out_region')
    if region:
        if get('stats_keep_region', False): region_str = region
        else:
            default = "Europe-SouthAsia-Australasia-Africa-NorthAmerica-SouthAmerica"
            region_str = default.replace(f"{region}-", '').replace(f"-{region}", '')
        return f"AEF_statistics_2019-2020_{region_str}.pkl"
    if get('years_stats') is not None: years = get('years_stats')
    elif get('temp_ablation', False): years = '-'.join(str(y) for y in get('trained_years'))
    else: years = '-'.join(str(y) for y in get('years'))
    return f"AEF_statistics_{years}_global.pkl"


def receptive_field(net):
    """Receptive field (px) of a loaded Net. NicoNet records it on its body (XceptionS2), which
    accounts for --rf_matches_patch; other architectures do not, so auto pred_crop refuses them."""
    rf = getattr(getattr(getattr(net, 'model', None), 'body', None), 'receptive_field', None)
    if rf is None:
        raise NotImplementedError(f"Cannot infer the receptive field of {type(getattr(net, 'model', net)).__name__}; pass an explicit --pred_crop.")
    return int(rf)


def output_layout(args):
    """
    Returns the number of quantile heads to map, and fails loudly on outputs this script would
    otherwise misread: channel 0 is taken as AGB, which is wrong for HL-Gaussian (bin logits)
    and for a log-transformed target (log-space AGB, and the smearing factor is not saved).
    """
    if getattr(args, 'hl', False):
        raise NotImplementedError('HL-Gaussian models are not supported: channel 0 is a bin logit, not AGB.')
    if getattr(args, 'log_transform', False):
        raise NotImplementedError('Log-target models are not supported: outputs are log(1 + AGB) and the smearing factor is not saved with the checkpoint.')
    if getattr(args, 'quantile', False):
        n_quantiles = len(args.quantiles)
        assert args.num_outputs == 1 + n_quantiles, f'num_outputs ({args.num_outputs}) != 1 + len(quantiles) ({n_quantiles}).'
        return n_quantiles
    return 0

#######################################################################################################################
# Code execution

def startup(stage):
    print(f"STARTUP {stage} at {time.time() - _T0:.1f}s", flush = True)


def run_inference():
    startup("imports done")

    # Get the command line arguments and set the global variables
    args, year, dataset_path, models, arch, saving_dir, tile_name, method, patch_size, pred_crop, masking, entity, dtype, mode, std, batch_size, factor, project, ckpt_dir = inf_parser()
    # Read now: the W&B run config is copied onto `args` below and could shadow same-named keys
    windowed, input_files, gdal_cache_mb, stitch = args.windowed, args.input_files, args.gdal_cache_mb, args.stitch
    num_workers, skip_nodata = args.num_workers, args.skip_nodata
    film_member, uint16_scale = args.film_member, args.uint16_scale
    gpu_decode, wait_for_inputs = args.gpu_decode and windowed, args.wait_for_inputs
    stub_dir = args.stub_inputs
    pipeline = args.pipeline and windowed
    # Writer process, forked now: before CUDA is initialised and before any thread exists (pred_writer.py).
    # Outputs are written there, so the GPU loop never waits for compression (GDAL holds the GIL).
    writer = AsyncWriter(max_pending = 2)
    precision, do_compile, compile_mode, config_cache = args.precision, args.compile, args.compile_mode, args.config_cache

    # Settings
    set_float32_matmul_precision('highest' if precision == 'fp32' else 'high')
    torch.backends.cudnn.allow_tf32 = precision != 'fp32'
    torch.backends.cudnn.benchmark = True                 # fixed tile size: let cuDNN pick the fastest kernels
    cpus_per_task = int(os.environ.get('SLURM_CPUS_PER_TASK', 8))   # env vars are strings; DataLoader needs an int
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Define the paths: config.sh at the repo root (AGBD_LOCAL_* / AGBD_CLUSTER_*; an environment
    # variable of the same name overrides a single key). Used here: 'aef_norm' (statistics),
    # 'aef' (default inputs), 'embeddings' (cat2vec models only).
    dataset_path = get_paths(local = (dataset_path == 'local'))
    dataset_path['saving_dir'] = saving_dir
    nodata_input = args.aef_nodata_input

    startup("args parsed")
    # Get the config of every model; they must share the output layout to be ensembled
    cache = {}
    if config_cache and os.path.exists(config_cache):
        with open(config_cache) as f: cache = json.load(f)
    keys = {m: f'{project}/{m}' for m in models}
    if all(k in cache for k in keys.values()):
        cfgs = {m: cache[keys[m]] for m in models}
        print(f'W&B configs read from cache {config_cache}', flush = True)
    else:
        api = wandb.Api()
        wandb_mapping, ckpt_mapping = get_mapping(api, project, names = models)
        missing = [m for m in models if m not in wandb_mapping]
        if missing: raise KeyError(f'Models not found in wandb project {WANDB_ENTITY}/{project}: {missing}')
        cfgs = {m: dict(api.run(f'{WANDB_ENTITY}/{project}/{wandb_mapping[m]}').config) for m in models}
        if config_cache:
            cache.update({keys[m]: cfgs[m] for m in models})
            os.makedirs(os.path.dirname(os.path.abspath(config_cache)), exist_ok = True)
            tmp = f'{config_cache}.{os.getpid()}.part'
            with open(tmp, 'w') as f: json.dump(cache, f, indent = 1)
            os.replace(tmp, config_cache)            # atomic: concurrent jobs never read a half-written file
            # what the next job will read must equal what this one used
            with open(config_cache) as f: assert all(json.load(f).get(keys[m]) == cfgs[m] for m in models), 'W&B config not JSON round-trippable'
    cfg = cfgs[models[0]]
    layout_keys = ['num_outputs', 'quantile', 'quantiles', 'hl', 'log_transform', 'in_features', 'aef', 'latlon']
    for m in models[1:]:
        diff = {k: (cfg.get(k), cfgs[m].get(k)) for k in layout_keys if cfg.get(k) != cfgs[m].get(k)}
        if diff: raise ValueError(f'{m} differs from {models[0]} and cannot be ensembled with it: {diff}')
    for key, value in cfg.items(): setattr(args, key, value)
    args = init_args_dataset(args)
    n_quantiles = output_layout(args)
    quantiles = list(args.quantiles) if n_quantiles else []

    def ckpt_path(m):
        # train.py saves <model_path>/<basename(model_name)>_best.ckpt ('local' runs use the wandb name)
        c = cfgs[m]
        fname = os.path.basename(c['model_name'])
        if fname == 'local': fname = m
        return join(ckpt_dir or c['model_path'], f'{fname}_best.ckpt')

    # Determine FiLM mode
    film = getattr(args, 'film', False)
    ensemble = getattr(args, 'ensemble', False)
    if ensemble and film:
        FILM_ENSEMBLE = True
        n_members = getattr(args, 'n_members', 1)
        assert len(models) == 1, "For FiLM ensemble, please specify only one model name."
        if film_member >= 0:                               # one member only: one forward pass per tile
            assert film_member < n_members, f"--film_member {film_member} but the model has {n_members} members"
            members, out_name = [film_member], f"{models[0]}_m{film_member}"
        else:
            members, out_name = list(range(n_members)), models[0]
        models = [models[0] for _ in members]
    elif film and not ensemble:
        raise NotImplementedError("FiLM with biome embeddings is not yet supported for AEF inference. Only FiLM ensemble mode is currently implemented.")
    else:
        FILM_ENSEMBLE = False
        n_members, members, out_name = None, None, '_'.join(models)

    dataset_path['embeddings'] += '/AGBD-Lite' if args.lite else '/AGBD'

    # Load the models
    if FILM_ENSEMBLE:
        inference_obj = Inference(arch = arch, model_name = models[0], ckpt_path = ckpt_path(models[0]), args = args, device = device)
        inf_models = [inference_obj.model] * len(models)
    else:
        inference_objects = [Inference(arch = arch, model_name = model_name, ckpt_path = ckpt_path(model_name), args = args, device = device) for model_name in models]
        inf_models = [inference_object.model for inference_object in inference_objects]
    channels_last = precision == 'fp16' or do_compile
    for net in {id(n): n for n in inf_models}.values():   # FiLM ensembles repeat the same object: prepare it once
        if channels_last: net.model = net.model.to(memory_format = torch.channels_last)
        net._eager = net.model                            # uncompiled, for the fp32 fallback
        if do_compile:
            net.model = torch.compile(net.model, mode = compile_mode)
            print('Model compiled (first batch triggers ~1 min of autotuning)', flush = True)
    
    startup("W&B configs + models loaded")
    # Auto context margin: every pixel of a tile's core must see real data over its whole
    # receptive field, so the margin is the largest RF half-width among the ensembled models.
    if pred_crop[0] < 0:
        c = max((receptive_field(m) - 1) // 2 for m in inf_models)
        pred_crop = [c] * 4
        print(f"pred_crop auto: {c} px (receptive field {2 * c + 1} px)")
    assert len(set(pred_crop)) == 1 and pred_crop[0] >= 0, f"pred_crop must be 4 equal non-negative values, got {pred_crop}"

    def tile_size(path):
        """Explicit --patch_size, or auto: block-aligned (block + 2 * margin) for a --windowed read
        of a file stored in square blocks >= 256 px, else 512."""
        if patch_size[0] > 0: P = list(patch_size)
        else:
            P = [512, 512]
            if windowed:
                with rs.open(path) as src: bh, bw = src.block_shapes[0]
                if bh == bw and bh >= 256: P = [bh + 2 * pred_crop[0]] * 2
        assert P[0] - 2 * pred_crop[0] > 0 and P[1] - 2 * pred_crop[0] > 0, \
            f"patch_size {P} leaves no core after removing a {pred_crop[0]} px margin on each side"
        return P

    # Load the input
    embeddings = load_embeddings(cfg, dataset_path, args.lite)
    # Normalisation statistics: the file the models were trained with (all ensembled models must agree)
    stats_files = {m: aef_stats_file(cfgs[m]) for m in cfgs}
    if len(set(stats_files.values())) > 1: raise ValueError(f'Models were trained with different AEF statistics: {stats_files}')
    stats_path = os.path.join(dataset_path['aef_norm'], stats_files[models[0]])
    print(f'AEF normalisation statistics: {stats_path}')
    with open(stats_path, mode = 'rb') as f: norm_values = pickle.load(f)

    # Right now, the implementation is such that the script runs inference on all of the files for AGBRef
    # TODO: implement flexibility in this, and also the ability to pass a UTM tile, and lookup the AEF tiles/files in it

    startup("ready to predict")
    # Files to predict: --input_files, or every AGBRef plot <id>/<id>.tiff of the AEF directory
    if input_files:
        tif_files = [Path(f) if os.path.isabs(f) else Path(dataset_path['aef']) / f for f in input_files]
        missing = [str(f) for f in tif_files if not f.is_file()]
        if missing and not wait_for_inputs: raise FileNotFoundError(f'--input_files not found: {missing}')
        out_names = [f.stem for f in tif_files]
    else:
        tif_files = sorted(Path(dataset_path['aef']).glob("*/*.tiff"))
        tif_files = [f for f in tif_files if f.stem == f.parent.name]
        out_names = [f.parent.name for f in tif_files]
    lut = aef_lookup_table(norm_values, nodata_input = nodata_input) if windowed else None
    print(f'AEF nodata input convention: {nodata_input}', flush = True)

    if stub_dir:
        assert input_files, '--stub_inputs deletes inputs: only with explicit --input_files'
        os.makedirs(stub_dir, exist_ok = True)
        assert all(os.path.realpath(f.parent) != os.path.realpath(stub_dir) for f in tif_files), 'stub dir must differ from the input dir'

    output_path = join(dataset_path['saving_dir'], arch, out_name)
    os.makedirs(output_path, exist_ok = True)

    # Record how these predictions were made, next to them (one file per invocation)
    git = lambda *a: subprocess.run(['git', '-C', REPO_DIR, *a], capture_output = True, text = True).stdout.strip()
    sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
    ckpts = sorted({ckpt_path(m) for m in set(models)})
    run_record = {'argv': sys.argv, 'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'host': os.uname().nodename,
                  'git_commit': git('rev-parse', 'HEAD'), 'git_dirty_deployment': git('status', '--porcelain', '--', 'deployment'),
                  'code_sha256': {f: sha(join(DEPLOY_DIR, f)) for f in ['inference_aef.py', 'inference_ds.py', 'pred_writer.py', 'models.py', 'nico_net_film.py', 'dataset.py']},
                  'ckpts': {c: sha(c) for c in ckpts}, 'stats_file': stats_path, 'stats_sha256': sha(stats_path),
                  'aef_nodata_input': nodata_input, 'members': members, 'pred_crop': pred_crop, 'precision': precision,
                  'compile': do_compile, 'n_inputs': len(tif_files), 'config_cache': config_cache,
                  'neighbours': args.neighbours, 'neighbours_sha256': sha(args.neighbours) if args.neighbours else None,
                  'neighbour_dir': args.neighbour_dir}
    with open(join(output_path, f"run_config_{time.strftime('%Y%m%d-%H%M%S')}_{os.getpid()}.json"), 'w') as f:
        json.dump(run_record, f, indent = 1, default = str)
    nw = cpus_per_task if num_workers < 0 else num_workers
    film_cfg = cfg.get('film', False)
    nan_f = float('nan')

    def wait_for(tif, plot_id):
        """Download-ahead: the file is written (atomically) by the fetcher."""
        if not wait_for_inputs: return
        t_w = time.time()
        while not tif.is_file():
            if time.time() - t_w > wait_for_inputs:
                raise TimeoutError(f'{tif} did not appear within {wait_for_inputs} s (download failed?)')
            time.sleep(2)
        if time.time() - t_w > 1: print(f"{plot_id}: waited {time.time() - t_w:.0f} s for the download", flush = True)

    # Neighbouring files (same grid) for the tile margins at file edges
    neighbours_all = None
    if args.neighbours:
        assert windowed, '--neighbours needs --windowed'
        with open(args.neighbours) as f: neighbours_all = json.load(f)
    def neighbours_of(tif):
        if neighbours_all is None: return None
        stem = Path(tif).stem
        if stem not in neighbours_all: raise KeyError(f'{stem} is not in {args.neighbours}: build it from the same manifest')
        out = {}
        for k, p in neighbours_all[stem].items():
            dr, dc = (int(v) for v in k.split(','))
            local = os.path.join(args.neighbour_dir, os.path.basename(p)) if args.neighbour_dir else None
            out[(dr, dc)] = local if local and os.path.isfile(local) else p
        return out

    def prepare(tif, plot_id):
        """--windowed: what a file needs besides its tiles. Output metadata (north-up), the nodata mask from the
        RAW band 1 (read once, shared with the tile skipping), and the tile list."""
        wait_for(tif, plot_id)
        P = tile_size(tif)
        with rs.open(tif) as src:
            meta = src.meta
            if src.transform.e > 0:                        # predictions come out north-up (see InferenceDatasetWindowed)
                meta = {**meta, 'transform': north_up_transform(src.transform, src.height)}
        nbs = neighbours_of(tif)
        dataset = InferenceDatasetWindowed(tif, P, pred_crop, lut, factor = factor, stitch = stitch, gdal_cache_mb = gdal_cache_mb,
                                           skip_nodata = skip_nodata, raw = gpu_decode, keep_valid = masking,
                                           neighbours = nbs, check = True)          # check: neighbours continue the grid
        pred_mask = ~dataset.valid if masking else None
        dataset.valid = None
        if skip_nodata:
            print(f"{plot_id}: {dataset.valid_fraction:.1%} valid AEF pixels; predicting {len(dataset)}/{dataset.n_tiles_all} tiles", flush = True)
        if nbs is not None:
            print(f"{plot_id}: {len(nbs)}/8 neighbours ({' '.join(f'{dr:+d},{dc:+d}' for dr, dc in sorted(nbs))}); margins elsewhere mirrored", flush = True)
        return dict(P = P, meta = meta, pred_mask = pred_mask, dataset = dataset)

    def finalize_and_save(predictions, pred_mask, meta, plot_id, tif):
        """Ensemble stats on the GPU, then hand the bands to the writer process. Returns the seconds this
        thread spent (the write itself runs in parallel; its time is on the WRITE line)."""
        t0 = time.time()
        # Band layout: 1 = AGB (mean head), then STD (ensemble spread, if written), then one band
        # per quantile level in increasing order. Every band carries its description.
        bands, np_dtype, nodata = finalize_bands(predictions, len(models), quantiles, dtype, uint16_scale, std,
                                                 pred_mask if masking else None)
        meta = {**meta, 'driver': 'GTiff', 'dtype': np_dtype, 'count': len(bands), 'nodata': nodata, 'compress': 'deflate',
                'predictor': 2 if dtype == 'uint16' else 3, 'tiled': True, 'blockxsize': 512, 'blockysize': 512,
                'BIGTIFF': 'IF_SAFER'}
        descs = [d + (' (Mg/ha)' if dtype == 'float32' else f' (Mg/ha x {uint16_scale:g})') for _, d in bands]
        scales = [1.0 / uint16_scale] * len(bands) if dtype == 'uint16' else None
        writer.submit([b for b, _ in bands], meta, descs, scales,
                      os.path.join(output_path, f'.{plot_id}.tif.part'),      # atomic: a killed job leaves no half file
                      os.path.join(output_path, f'{plot_id}.tif'), plot_id)
        if stub_dir: writer.submit_stub(tif, stub_dir)
        return time.time() - t0

    def timing_line(plot_id, seconds, predict_s, st, tiles, valid_fraction, post_s):
        gpu_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        print(f"TIMING file={plot_id} seconds={seconds:.1f} predict_s={predict_s:.1f} "
              f"data_wait_s={st.get('data_wait_s', nan_f):.1f} gpu_s={st.get('gpu_s', nan_f):.1f} "
              f"batches={st.get('batches', 0)} fp32_fallbacks={st.get('fp32_fallbacks', 0)} tiles={tiles} valid_fraction={valid_fraction} "
              f"peak_gpu_gb={gpu_gb:.1f} peak_pss_gb={st.get('peak_pss_gb', nan_f):.1f} post_s={post_s:.1f}", flush = True)

    if not pipeline:
        # One DataLoader per file (the former loop), with the GPU post-processing and the writer process.
        for tif, plot_id in zip(tif_files, out_names) :
            if windowed:
                pr = prepare(tif, plot_id)                 # waits for the download
                t_file = time.time()
                P, meta, pred_mask, dataset = pr['P'], pr['meta'], pr['pred_mask'], pr['dataset']
                if skip_nodata and len(dataset) == 0:
                    print(f"{plot_id}: no valid pixels, skipped (no output written)")
                    if stub_dir: writer.submit_stub(tif, stub_dir)
                    continue
            else:
                wait_for(tif, plot_id)
                t_file = time.time()
                P = tile_size(tif)
                file_name = str(tif.relative_to(dataset_path['aef'])).replace('.tiff', '') if not input_files else str(tif.with_suffix(''))
                img, pred_mask, meta = load_input(dataset_path if not input_files else {'aef': '/'}, file_name, norm_values, masking = masking, nodata_input = nodata_input)
                ds_cfg = {**cfg, 'film': False} if FILM_ENSEMBLE else cfg  # FiLM ensemble doesn't need biome data from the dataset
                dataset = InferenceDataset_v3(img, P, pred_crop, ds_cfg, embeddings = embeddings, mode = mode, factor = factor, stitch = stitch)
            if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
            print(f"{plot_id}: {dataset.pred_height}x{dataset.pred_width} px, {len(dataset)} tiles of {P[0]} px "
                  f"(margin {pred_crop[0]}, core {P[0] - 2 * pred_crop[0]}), {'windowed' if windowed else 'in-memory'} read")
            # timeout: a crashed or stuck worker raises instead of hanging the job until its time limit
            dataloader = DataLoader(dataset, batch_size = batch_size, shuffle = False, collate_fn = collate_tiles,
                                    num_workers = nw, timeout = 600 if nw > 0 else 0, pin_memory = device.type == 'cuda')
            t_pred0 = time.time()
            predictions = efficient_predict_tile_v3(dataloader, inf_models, device, dataset.pred_height, dataset.pred_width, film = film_cfg, film_ensemble = FILM_ENSEMBLE, n_members = n_members, n_quantiles = n_quantiles, members = members,
                                                   lut = lut if gpu_decode else None, precision = precision, compiled = do_compile, as_tensor = True)
            t_pred = time.time() - t_pred0
            post_s = finalize_and_save(predictions, pred_mask, meta, plot_id, tif)
            del predictions
            timing_line(plot_id, time.time() - t_file, t_pred, getattr(efficient_predict_tile_v3, 'last_stats', {}), len(dataset),
                        getattr(dataset, 'valid_fraction', None), post_s)
    else:
        # ONE DataLoader for all files: workers persist and run ahead into the next file, so the GPU never
        # waits for a file's first batch. Each file has its own accumulator; it is finalised as soon as its
        # last tile is in, while later files keep streaming. Same tiles, same per-tile maths as above.
        assert windowed, '--pipeline needs --windowed'
        prep_pool, preps = ThreadPoolExecutor(1), {}       # file preparation (band-1 read) ahead of the GPU
        def prep(i):
            if i < len(tif_files) and i not in preps: preps[i] = prep_pool.submit(prepare, tif_files[i], out_names[i])
            return preps.get(i)
        prep(0); prep(1)
        P0 = prep(0).result()['P']
        mds = MultiFileWindowed(tif_files, P0, pred_crop, lut, factor = factor, stitch = stitch, gdal_cache_mb = gdal_cache_mb,
                                skip_nodata = skip_nodata, raw = gpu_decode, wait_for_inputs = wait_for_inputs,
                                neighbours = [neighbours_of(t) for t in tif_files])
        loader = DataLoader(mds, batch_size = batch_size, shuffle = False, collate_fn = collate_tiles_multi, num_workers = nw,
                            timeout = max(600, wait_for_inputs + 600) if nw > 0 else 0, pin_memory = device.type == 'cuda')
        channels_last = precision == 'fp16' or do_compile
        sync = (lambda: torch.cuda.synchronize()) if device.type == 'cuda' else (lambda: None)
        n_channels = 1 + n_quantiles
        acc, finished = {}, set()
        fb = dict(fp32_fallbacks = 0)
        peak_pss, t_last_sample = 0.0, 0.0

        def open_file(i):
            pr = prep(i).result(); prep(i + 1); prep(i + 2)
            assert pr['P'] == P0, f"{tif_files[i]}: tile size {pr['P']} differs from the first file's {P0} (different block size?)"
            ds = pr['dataset']
            acc_bytes = 4 * ds.pred_height * ds.pred_width * (len(inf_models) * n_channels + 1)
            adev = device if acc_bytes / 1e9 <= 4.0 else torch.device('cpu')
            acc[i] = dict(summed = torch.zeros((len(inf_models), n_channels, ds.pred_height, ds.pred_width), dtype = torch.float32, device = adev),
                          sumw = torch.zeros((ds.pred_height, ds.pred_width), dtype = torch.float32, device = adev),
                          adev = adev, done = 0, n = len(ds), pr = pr, data_wait_s = 0.0, gpu_s = 0.0, batches = 0, fb = 0)

        t_prev = t_ready = time.time()
        with torch.inference_mode():
            for patch, biome_emb, place, crops, weights, fids in loader:
                t_got = time.time()
                if t_got - t_last_sample > 5: peak_pss = max(peak_pss, tree_pss_gb()); t_last_sample = t_got
                for i in fids:
                    if i not in acc: open_file(i)
                adev = acc[fids[0]]['adev']
                assert all(acc[i]['adev'] == adev for i in fids)
                fb0 = fb['fp32_fallbacks']
                outs = forward_batch(patch, biome_emb, inf_models, device, adev, batch_size, film_cfg, FILM_ENSEMBLE, n_members, members,
                                     lut if gpu_decode else None, precision, channels_last, n_quantiles, fb)
                for j, ((r0, r1, c0, c1), (v1, v2, h1, h2), w, i) in enumerate(zip(place, crops, weights, fids)):
                    a = acc[i]; w = w.to(adev)
                    a['sumw'][r0 : r1, c0 : c1] += w
                    for model_dim, preds in enumerate(outs):
                        a['summed'][model_dim, :, r0 : r1, c0 : c1] += preds[j, :, v1 : v2, h1 : h2] * w
                    a['done'] += 1
                sync(); t_done = time.time()
                for i in set(fids):                        # time split between the files of the batch
                    f = fids.count(i) / len(fids); a = acc[i]
                    a['data_wait_s'] += (t_got - t_ready) * f; a['gpu_s'] += (t_done - t_got) * f; a['batches'] += f
                    a['fb'] += fb['fp32_fallbacks'] - fb0 if i == fids[0] else 0
                t_ready = t_done

                for i in sorted(i for i in set(fids) if acc[i]['done'] == acc[i]['n']):
                    a = acc.pop(i); ds = a['pr']['dataset']
                    sw = a['sumw']
                    n_unc = int((sw == 0).sum())
                    if n_unc: print(f"{n_unc} px ({n_unc / sw.numel():.1%}) not covered by any predicted tile -> NaN (nodata); expected where tiles were skipped as nodata.")
                    predictions = torch.where(sw > 0, a['summed'] / torch.clamp(sw, min = torch.finfo(torch.float32).tiny),
                                              torch.tensor(nan_f, device = a['adev']))
                    del a['summed'], a['sumw'], sw
                    post_s = finalize_and_save(predictions, a['pr']['pred_mask'], a['pr']['meta'], out_names[i], tif_files[i])
                    del predictions
                    t_now = time.time()
                    peak_pss = max(peak_pss, tree_pss_gb())
                    # seconds = time since the previous file was finalised: these add up to the job's predict time
                    timing_line(out_names[i], t_now - t_prev, t_now - t_prev,
                                dict(data_wait_s = a['data_wait_s'], gpu_s = a['gpu_s'], batches = round(a['batches']),
                                     fp32_fallbacks = a['fb'], peak_pss_gb = peak_pss), a['n'], ds.valid_fraction, post_s)
                    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
                    finished.add(i); t_prev = t_now; t_ready = time.time()

        # Files that never produced a tile: all nodata (skipped, no output) or an error.
        for i in range(len(tif_files)):
            if i in finished: continue
            pr = prep(i).result()
            if len(pr['dataset']) == 0:
                print(f"{out_names[i]}: no valid pixels, skipped (no output written)")
                if stub_dir: writer.submit_stub(tif_files[i], stub_dir)
            else: raise RuntimeError(f"{out_names[i]}: {acc.get(i, {}).get('done', 0)}/{len(pr['dataset'])} tiles predicted; the loader ended early")
        prep_pool.shutdown()

    writer.close()


if __name__ == '__main__':
    t0 = time.time()
    run_inference()
    ttotal = time.time() - t0
    print(f'Inference done! in: {str(timedelta(seconds=ttotal))}.')