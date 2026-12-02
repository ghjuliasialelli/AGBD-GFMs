"""

Set-up of argument parsing for models training. Defines the `setup_parser()` function, which returns an `ArgumentParser()`
object containing the command-line arguments.

"""

import argparse

def str2bool(v):
    """ 
    Helper function to parse a string into a boolean.
    
    Args:
     - v (str) : input string to be parsed
    
    Returns:
     - bool : parsed boolean value
    """
    if v in ['true', 'True', 'TRUE']: return True
    elif v in ['false', 'False', 'FALSE']: return False
    else: raise argparse.ArgumentTypeError(f"Either 'true' or 'false' expected, got {v}.")


def strOrFloat(v):
    """
    Helper function to parse a string into a float if possible, otherwise return the string.
    
    Args:
     - v (str) : input string to be parsed
    
    Returns:
     - float or str : parsed float value or original string
    """
    try: return float(v)
    except: return v

def StrOrNone(v):
    """
    Helper function to parse a string if possible, otherwise return None.
    
    Args:
     - v (str) : input string to be parsed
    
    Returns:
     - str or None : parsed string value or None
    """
    if v in ['None', 'none', 'NONE']: return None
    else: return v

def setup_parser():
    """ 
        Main function. Returns an `ArgumentParser()` object containing the command-line arguments.
    """

    parser = argparse.ArgumentParser()

    parser.add_argument('--model_path', required = True, type = str, help = 'Path to the folder where models should be saved.')
    parser.add_argument('--model_name', required = True, type = str, help = 'Model name, used as the .pth filename to save it.')

    # Weights & Biases. --wandb_project isolates a study from the default per-architecture
    # project; --exp_name labels the run so a SLURM job id is not the only identifier.
    parser.add_argument('--wandb_project', type = str, default = '', help = "W&B project. Empty falls back to --arch (the historical behaviour).")
    parser.add_argument('--exp_name', type = str, default = '', help = "Short experiment label, used as a W&B tag and run-name prefix. Does not affect checkpoint filenames.")

    parser.add_argument('--num_gpus', required = True, type = int, help = 'Number of GPUs to use for training, in total.')
    parser.add_argument('--num_cpus', required = True, type = int, help = 'Number of CPUs to use for training, per process.')

    # Dataset #################################################################################################################################################
    parser.add_argument("--dataset_path", type = str, required = True, help = 'Path to the dataset.')
    parser.add_argument("--augment", type = str2bool, default = 'false', help = 'Whether to perform data augmentation.')
    parser.add_argument("--norm", type = str2bool, default = 'false', help = 'Whether to normalize the agbd.')
    parser.add_argument("--chunk_size", type = int, default = 1, help = 'Internal chunk size of the hdf5.')
    parser.add_argument("--loader_workers", type = int, default = 0, help = 'DataLoader workers; 0 means use --num_cpus. HDF5 reads are seek-bound so workers sit blocked on I/O -- oversubscribing past the CPU count is expected here.')
    parser.add_argument("--prefetch_factor", type = int, default = 6, help = 'Batches prefetched per DataLoader worker.')
    # Training speed. Defaults reproduce the earlier runs exactly.
    parser.add_argument("--val_check_interval", type = float, default = 0.5, help = 'Fraction of a training epoch between validations (1.0 = once per epoch).')
    parser.add_argument("--test_during_fit", type = str2bool, default = 'true', help = 'Also evaluate the test set at every validation (monitoring only: checkpoints and early stopping use val). false: evaluate val+test once at the end with the best checkpoint.')
    parser.add_argument("--test_best_every", type = int, default = 1, help = 'With --test_during_fit false: test the best checkpoint so far, if it changed, at most every N epochs (0 = only at the end).')
    parser.add_argument("--precision", type = str, default = '32', choices = ['32', 'bf16-mixed', '16-mixed'], help = 'Lightning precision. Mixed precision: ~1.6x GPU throughput for nico (3090).')
    parser.add_argument("--channels_last", type = str2bool, default = 'false', help = 'channels_last memory layout for the model (pairs with mixed precision).')
    parser.add_argument("--limit_train_batches", type = float, default = 1.0, help = 'Lightning limit_train_batches (fraction, or a count if > 1): smoke tests and benchmarks.')
    parser.add_argument("--limit_val_batches", type = float, default = 1.0, help = 'Lightning limit_val_batches (fraction, or a count if > 1).')
    parser.add_argument("--save_test_preds", type = str2bool, default = 'false', help = 'Write the test predictions and labels (test-loader order, single GPU) to <model_path>/<name>_test_preds.npz at every test pass; the last write is the best checkpoint. For stratified analysis offline (BIOMASS/scripts/test_metrics.py).')
    parser.add_argument("--scalar_cache_dir", type = str, default = '', help = 'Where to keep the GEDI scalar .npz cache. Defaults to alongside the HDF5s -- set this to persistent storage when the h5 path is $TMPDIR, or the cache is rebuilt every job.')

    parser.add_argument("--lite", type = str2bool, default = 'false', help = 'Whether to use the Lite version of the dataset.')
    parser.add_argument("--lite_eval_big", type = str2bool, default = 'false', help = 'Whether to use the normal test set even when training on the Lite dataset.')
    parser.add_argument("--lite_chunk_size", type = int, default = 32, help = 'Chunk size to use when training on the Lite dataset.')

    parser.add_argument("--aef", type = str2bool, default = 'false', help = 'Whether to include the AEF patches in the input.')
    parser.add_argument("--tessera", type = str2bool, default = 'false', help = 'Whether to include the TESSERA embeddings in the input. Currently only supported with --lite.')
    parser.add_argument("--drop_overlaps", type = str2bool, default = 'false', help = 'Whether to drop the AGBD test patches that are in the AEF train set.')

    parser.add_argument("--hold_out_region", type = StrOrNone, default = None, help = 'Whether to hold out a region for testing.')
    parser.add_argument("--keep_region", type = str2bool, default = 'false', help = 'Whether to keep only the hold-out region instead of discarding it.')
    # Stats-file selection is decoupled from sample filtering. Both are REQUIRED:
    # callers (train + eval scripts) must pass them explicitly. No fallback.
    parser.add_argument("--stats_hold_out_region", type = StrOrNone, required = True, help = 'Region whose stats file to load. Pass "None" for global stats.')
    parser.add_argument("--stats_keep_region", type = str2bool, required = True, help = 'Whether the stats file is for the kept region (true) or its complement (false).')

    parser.add_argument("--predict", type = str, default = 'agbd', help = 'Whether to predict agbd, rh98 or biome.')

    # Model ###################################################################################################################################################
    
    parser.add_argument("--arch",   required = True, type = str, help = 'Network architecture.')
    parser.add_argument("--model_idx", type = int, default = 0, help = 'Model ID, within the ensemble.')
    parser.add_argument("--loss_fn", required = True, type = str, help = 'Which loss function to use for the training. Can be: `RMSE`, `GNLL`, `LNLL`. Not considered if `mt_weighting` is `uncertainty`.')

    # inputs
    parser.add_argument("--latlon", type = str2bool, default = 'true', help = 'Whether to include `lon_1` and `lon_2` in the input features.')
    parser.add_argument("--ch", type = str2bool, default = 'false', help = 'Whether to include the `ch` and `ch_std` patches in the input.')
    parser.add_argument("--bands", type = str, nargs = '*', help = 'Sentinel-2 bands (e.g., `B12`) to consider as input for the model.' )
    parser.add_argument("--in_features", required = True, type = int, help = 'Number of features provided as input to the model.')
    parser.add_argument("--s1", type = str2bool, default = 'false', help = 'Whether to include the S1 patches in the input.')
    parser.add_argument("--alos", type = str2bool, default = 'false', help = 'Whether to include the ALOS patches in the input.')
    parser.add_argument("--lc", type = str2bool, default = 'false', help = 'Whether to include the LC patches in the input.')
    parser.add_argument("--dem", type = str2bool, default = 'false', help = 'Whether to include the DEM patches in the input.')
    parser.add_argument("--gedi_dates", type = str2bool, default = 'false', help = 'Whether to include the GEDI dates in the input.')
    parser.add_argument("--s2_dates", type = str2bool, default = 'false', help = 'Whether to include the S2 date and DOY in the input.')
    parser.add_argument("--s2_day", type = str2bool, default = 'false', help = 'Whether to include the S2 date in the input.')
    parser.add_argument("--s2_doy", type = str2bool, default = 'false', help = 'Whether to include the S2 DOY in the input.')
    parser.add_argument("--topo", type = str2bool, default = 'false', help = 'Whether to include more topological information (slope and aspect).')
    parser.add_argument("--aspect", type = str2bool, default = 'false', help = 'Whether to include the aspect.')
    parser.add_argument("--slope", type = str2bool, default = 'false', help = 'Whether to include the slope.')
    parser.add_argument("--ft_cat2vec", type = str2bool, default = 'false', help = 'Whether to use the cat2vec embeddings for the LC data.')
    parser.add_argument("--ft_onehot", type = str2bool, default = 'false', help = 'Whether to use the one-hot encoding for the LC data.')
    parser.add_argument("--ft_sincos", type = str2bool, default = 'false', help = "Whether to use sine/cosine embeddings for the LC data.")

    # Whether to randomly drop the S2 data
    parser.add_argument("--train_mask", type = str2bool, default = 'false', help = 'Whether to randomly drop the S2 data.')
    parser.add_argument("--val_mask", type = str2bool, default = 'false', help = 'Whether to randomly drop the S2 data.')
    parser.add_argument("--test_mask", type = str2bool, default = 'false', help = 'Whether to randomly drop the S2 data.')

    # whether to log transform the AGB
    parser.add_argument("--log_transform", type = str2bool, default = 'false', help = "Whether to log transform the AGB values.")
    parser.add_argument("--smearing", type = str2bool, default = 'false', help = "Apply Duan smearing bias correction when back-transforming log-target predictions.")

    # whether to over-sample from the minority AGB bins
    parser.add_argument("--oversampling", type = str2bool, default = 'false', help = "Whether to log transform the AGB values.")

    # Label Distribution Smoothing (LDS): reweight the loss by inverse smoothed label density
    parser.add_argument("--lds", type = str2bool, default = 'false', help = "Whether to use Label Distribution Smoothing to reweight the training loss.")
    parser.add_argument("--lds_reweight", type = str, default = 'sqrt_inv', help = "LDS reweighting scheme: 'sqrt_inv' or 'inv'.")
    parser.add_argument("--lds_ks", type = int, default = 5, help = "LDS Gaussian kernel size (odd).")
    parser.add_argument("--lds_sigma", type = float, default = 2.0, help = "LDS Gaussian kernel standard deviation.")
    parser.add_argument("--slope_weights", type = str2bool, default = 'false', help = "Inverse-variance per-sample loss weights from the footprint's DEM slope (multiplies any LDS weights). See GEDI/gedi-geoloc-exp, Stage 1b.")
    parser.add_argument("--slope_metrics", type = str2bool, default = 'false', help = "Log val/test RMSE and mean error stratified by footprint DEM slope (no effect on the loss). Implied by --slope_weights; use it on baselines for comparison.")
    parser.add_argument("--slope_weights_file", type = str, default = 'helper/slope_weights.csv', help = "CSV with columns slope_lo_deg, slope_hi_deg, weight (relative label-noise variance vs slope), relative to train.py or absolute.")
    parser.add_argument("--lds_dist_file", type = str, default = 'helper/distributions/agbd_distribution_train_bin1.pkl', help = "Path to the empirical AGB label histogram (pkl), relative to train.py or absolute.")

    # Feature Distribution Smoothing (FDS): train-only calibration of center-pixel features
    parser.add_argument("--fds", type = str2bool, default = 'false', help = "Whether to use Feature Distribution Smoothing.")
    parser.add_argument("--fds_ks", type = int, default = 5, help = "FDS Gaussian kernel size (odd).")
    parser.add_argument("--fds_sigma", type = float, default = 2.0, help = "FDS Gaussian kernel standard deviation.")
    parser.add_argument("--fds_momentum", type = float, default = 0.9, help = "EMA momentum for FDS running feature statistics.")
    parser.add_argument("--fds_start_update", type = int, default = 0, help = "Epoch at which to start updating FDS statistics.")
    parser.add_argument("--fds_start_smooth", type = int, default = 1, help = "Epoch at which to start applying FDS calibration.")

    # HL-Gaussian (histogram loss): K-bin classification head trained with Gaussian soft targets
    parser.add_argument("--hl", type = str2bool, default = 'false', help = "Whether to use the HL-Gaussian histogram loss.")
    parser.add_argument("--hl_bins", type = int, default = 100, help = "Number of histogram bins (must equal num_outputs).")
    parser.add_argument("--hl_vmin", type = float, default = 0.0, help = "Lower edge of the HL-Gaussian value range.")
    parser.add_argument("--hl_vmax", type = float, default = 500.0, help = "Upper edge of the HL-Gaussian value range.")
    parser.add_argument("--hl_sigma_factor", type = float, default = 2.0, help = "Gaussian soft-target std as a multiple of the bin width.")

    # RankSim: ranking-similarity regularizer on the penultimate features
    parser.add_argument("--ranksim", type = str2bool, default = 'false', help = "Whether to add the RankSim regularizer.")
    parser.add_argument("--ranksim_weight", type = float, default = 1.0, help = "Weight of the RankSim regularization term.")
    parser.add_argument("--ranksim_lambda", type = float, default = 2.0, help = "Interpolation strength for the RankSim black-box ranking gradient.")

    # Balanced MSE (BMC variant): closed-form reweighted MSE with a learnable noise scale
    parser.add_argument("--balanced_mse", type = str2bool, default = 'false', help = "Whether to use the Balanced MSE (BMC) loss.")
    parser.add_argument("--bmc_init_sigma", type = float, default = 1.0, help = "Initial Balanced-MSE noise sigma.")
    parser.add_argument("--bmc_sigma_lr", type = float, default = 0.01, help = "Learning rate for the Balanced-MSE noise sigma.")

    # Quantile regression: channel 0 = mean head (--loss_fn, LDS weights), channels 1..K = quantiles (pinball loss)
    parser.add_argument("--quantile", type = str2bool, default = 'false', help = "Whether to add quantile heads (pinball loss) next to the mean head.")
    parser.add_argument("--quantiles", type = float, nargs = '+', default = [0.1, 0.5, 0.9], help = "Quantile levels, strictly increasing in (0, 1). num_outputs must equal 1 + len(quantiles).")
    parser.add_argument("--qr_sort", type = str2bool, default = 'true', help = "Sort the quantile outputs (monotone rearrangement) so they cannot cross.")
    parser.add_argument("--qr_weight", type = float, default = 1.0, help = "Weight of the pinball loss relative to the mean-head loss.")

    # BIOMASS (Models/GlobalMap/BIOMASS): footprint files, row subset, extra inputs and auxiliary heads.
    # All default off, so existing runs are unchanged.
    parser.add_argument("--bm_dir", type = str, default = '', help = 'Directory of the BIOMASS footprint files (<h5>__<tile>.npz) and BIOMASS_statistics.pkl.')
    parser.add_argument("--bm_subset", type = str, default = 'none', choices = ['none', 'covered', 'stable', 'valid'],
                        help = "Restrict every split to footprints: 'covered' by a BIOMASS L2a frame; 'stable' = covered and stable since the GEDI year; 'valid' = stable and with valid BIOMASS pixels.")
    parser.add_argument("--bm_inputs", type = str, nargs = '*', default = [], help = 'BIOMASS layers to add as input channels (e.g. hh vh vv inc_angle, or hh vh vv fh). An availability channel is added automatically.')
    parser.add_argument("--aux_targets", type = str, nargs = '*', default = [], choices = ['rh98', 'bm_fh'], help = 'Auxiliary regression heads next to AGBD (channels 1..K), trained on normalised targets.')
    parser.add_argument("--aux_weights", type = float, nargs = '*', default = [], help = 'Loss weight per auxiliary target (same order as --aux_targets).')

    # embeddings for the FiLM layers
    parser.add_argument("--emb_cat2vec", type = str2bool, default = 'false', help = 'Whether to use the cat2vec embeddings for the biome (for FiLM).')
    parser.add_argument("--emb_onehot", type = str2bool, default = 'false', help = 'Whether to use the one-hot encoding for the biome (for FiLM).')
    parser.add_argument("--emb_dist", type = str2bool, default = 'false', help = "Whether to encode the patch's biomes distribution (for FiLM).")
    parser.add_argument("--emb_sincos", type = str2bool, default = 'false', help = "Whether to use sine/cosine embeddings for the biome (for FiLM).")

    # residuals
    parser.add_argument("--residuals", type = str2bool, default = 'false', help = 'Whether to include CHM - GEDI residuals.')
    parser.add_argument("--res_norm", type = str2bool, default = 'false', help = 'Normalize the residuals (instead of computing them from normalized CH and RH98).')
    parser.add_argument("--res_film", type = str2bool, default = 'false', help = 'Give the central pixel offset to the FiLM layers for conditioning.')
    parser.add_argument("--res_in", type = str2bool, default = 'false', help = 'Give the patch residuals to the model as input.')
    parser.add_argument("--res_in_central", type = str2bool, default = 'false', help = "Compute the patch's residuals as CH_central - RH98_central.")
    parser.add_argument("--res_in_patch", type = str2bool, default = 'false', help = "Compute the patch's residuals as CH_patch - RH98_central.")

    # FiLM arguments
    parser.add_argument("--biome_dim", type = int, default = 128, help = 'Biome embedding dimension for FiLM.')
    parser.add_argument("--emb_dim", type = int, help = 'Dimensionality of the biome embeddings (2 for sine/cosine, 5 for cat2vec).')
    parser.add_argument("--linear_emb", type = str2bool, default = 'false', help = 'Whether to use a Linear layer instead of an MLP for the embeddings.')
    parser.add_argument("--region", type = str2bool, default = 'false', help = 'Whether to put the GEDI region_cla in the FiLM layers.')
    parser.add_argument("--biome", type = str2bool, default = 'false', help = 'Whether to put the biome in the FiLM layers.')
    parser.add_argument("--bn", type = str, default = 'yes', help = 'Batch Norm experiments for FiLM layers.')
    parser.add_argument("--rh98_film", type = str2bool, default = 'false', help = 'Whether to give the RH98 to the FiLM layers.')
    parser.add_argument("--ensemble", type = str2bool, default = 'false', help = 'Whether to do ensemble FiLM.')
    parser.add_argument("--n_members", type = int, default = 1, help = 'Number of members in the ensemble FiLM.')

    # outputs 
    parser.add_argument("--num_outputs", required = True, type = int, help = 'Number of features outputed by the model.')
    parser.add_argument("--norm_strat", type = str, required = True, help = 'Normalization strategy, one of `pct`, `min_max` and `mean_std`.')
    parser.add_argument("--prob_norm", type = str2bool, default = 'false', help = 'Whether to normalize lc_prob and the slope.')

    # teacher student architecture
    parser.add_argument("--teacher", type = str, default = '', help = 'Teacher model to load.')
    parser.add_argument("--teacher_arch", type = str, default = 'nico_film', help = 'Teacher model architecture.')
    parser.add_argument("--teacher_inpaint", type = str2bool, default = 'false', help = 'Whether to inpaint the central pixel GT in the dense labels.')
    parser.add_argument("--ndvi", type = str2bool, default = 'false', help = 'NDVI sanity check setting.')
    parser.add_argument("--crop", type = str2bool, default = 'false', help = 'Crop the 25x25 patches to 15x15 patches.')
    parser.add_argument("--slide", type = str2bool, default = 'true', help = 'Crop the 25x25 patches to 15x15 patches.')

    # Dense/sparse supervision
    # Quality approach
    parser.add_argument("--quality", type = str2bool, default = 'false', help = 'Use QualityLoss.')
    parser.add_argument("--mixed", type = str, default = 'false', help = 'Whether to use mixed loss for the Student training.')
    parser.add_argument("--cutoff", default = 0.5, type = float, help = 'Cut-off for mixed learning.')
    parser.add_argument("--mixed_version", default = 1, type = int, help = 'Mixed loss version.')
    # Balanced approach
    parser.add_argument("--balanced", type = str2bool, default = 'false', help = 'Use BalancedLoss.')
    parser.add_argument("--_lambda", type = strOrFloat, default = 'N/A', help = 'How to balance sparse and dense supervision.')
    parser.add_argument("--filter", type = str, default = 'N/A', help = 'How to filter the pseudo-labels.')
    # Pseudo labels only
    parser.add_argument("--pl_only", type = str2bool, default = 'false', help = 'Only train on the dense labels.')
    # Conditioning the output on the CH distribution
    parser.add_argument("--sim_dist", type = str2bool, default = 'false', help = 'Output and CH must have a similar distribution.')
    parser.add_argument("--similarity", type = str, default = 'N/A', help = 'Similarity measure to use.')
    parser.add_argument("--similarity_weight", type = float, default = 1.0, help = 'Weight of the similarity loss.')
    parser.add_argument("--SCC_ws", type = int, default = 8, help = 'Window size for the SCC similarity measure.')
    parser.add_argument("--SCC_softmax", type = str2bool, default = 'false', help = 'Apply softmax to the images before SCC.')

    # AGB residuals
    parser.add_argument("--agb_residuals", type = str2bool, default = 'false', help = 'Use AGB residuals.')
    parser.add_argument("--agb_residuals_file", type = str, default = 'N/A', help = 'File from which to read the AGB residuals statistics.')
    parser.add_argument("--agb_res_all", type = str2bool, default = 'false', help = 'Use all available statistics.')
    parser.add_argument("--agb_res_one", type = str, default = 'N/A', help = 'Which statistic to use.')
    parser.add_argument("--agb_residuals_film", type = str2bool, default = 'false', help = 'Use AGB residuals for FiLM layer.')


    # Training ################################################################################################################################################

    # debug flags
    parser.add_argument("--debug_latlon", type = str2bool, default = 'true', help = 'DEPRECATED and ignored: lat/lon are now always decoded correctly as sign(decimal)*(abs(decimal)+offset). Kept so existing run scripts still parse.')
    parser.add_argument("--new_stats", type = str2bool, default = 'false', help = 'Whether to use the newly computed statistics.')

    # model
    parser.add_argument("--n_epochs", default = 100, type = int, help = 'Number of epochs.')
    parser.add_argument("--batch_size", default = 256, type = int, help= 'Batch size.')
    parser.add_argument("--years", type = int, nargs = '+', help = 'Year of the dataset.')
    parser.add_argument("--trained_years", type = int, nargs = '+', help = 'Years used for training.')
    parser.add_argument("--temp_ablation", type = str2bool, default = 'false', help = 'Whether to do the temporal ablation experiments.')
    parser.add_argument("--subsample_2020", type = str2bool, default = 'false', help = 'Whether to subsample the 2020 data to the same number of samples as 2019.')
    parser.add_argument("--years_stats", type = StrOrNone, default = 'None', help = 'Years to consider for the normalization statistics, in the format "2019-2020". If None, it will be inferred from the years or trained_years arguments.')
    parser.add_argument("--pretrained_model", type = str, default = 'None', help = 'Model.')
    parser.add_argument("--freeze_shared", type = str2bool, default = 'true', help = 'Whether to freeze the backbone layers.')
    parser.add_argument("--random_spec", type = str2bool, default = 'false', help = 'Whether to randomly initialize the specialized layers.')
    parser.add_argument("--scramble", type = str2bool, default = 'false', help = 'Whether to scramble the biome heads.')
    parser.add_argument("--num_spec_layers", type = int, default = 1, help = 'Number of specialized layers to add to the model.')
    parser.add_argument("--sigreg_lambda", type = float, default = 0.0, help = 'Weight for the SigREG loss.')

    # FCN model arguments
    parser.add_argument("--channel_dims", type = int, nargs = '*', help = 'List of channel feature dimensions.')
    parser.add_argument("--downsample", type = str2bool, default = 'false', help = 'Whether to downsample the patches from 10m resolution to 50m resolution.')
    parser.add_argument("--max_pool", type = str2bool, default = 'false', help = 'Whether to use max pooling after each convolutional layer.')
    
    # UNet model arguments
    parser.add_argument("--leaky_relu", type = str2bool, default = 'false', help = 'Whether to use leaky ReLU activation functions.')

    # Nico model arguments
    parser.add_argument("--num_sepconv_blocks", type = int, default = 8, help = 'Number of sepconv blocks.')
    parser.add_argument("--rf_matches_patch", type = str2bool, default = 'false', help = "nico only: make the receptive field equal the (odd) patch size by turning some depthwise convs 1x1, keeping all blocks. The centre pixel then never depends on padding.")
    parser.add_argument("--num_sepconv_filters", type = int, default = 728, help = 'Number of sepconv filters.')
    parser.add_argument("--long_skip", type = str2bool, default = 'false', help = 'Whether to long-skip.')
    parser.add_argument("--only_entry", type = str2bool, default = 'false', help = 'Whether to long-skip.')
    parser.add_argument("--returns", type = str, default = 'dense', help = 'Whether to return dense or pixel-wise predictions.')

    # common to all
    parser.add_argument("--padding_mode", type = str, default = 'replicate', help = 'Padding mode of the 3x3 depthwise convs (zeros, reflect, replicate, valid; default replicate).')

    # optimizer & scheduler
    parser.add_argument("--lr", default = 1e-4, type = float, help = 'Learning rate.')
    parser.add_argument("--step_size", default = 30, type = int, help = 'Period of learning rate decay.')
    parser.add_argument("--gamma", default = 0.1, type = float, help = 'Multiplicative factor of learning rate decay.')
    parser.add_argument("--l2", default = 0.0, type = float, help = 'Weight decay (L2 penalty).')

    # early stopping
    parser.add_argument("--patience", default = 3, type = int, help = 'Number of checks with no improvements after which training will be stopped.')
    parser.add_argument("--min_delta", default = 0.0, type = float, help = 'Minimum change in the monitored quantity to qualify as improvement.')

    # re-balancing
    parser.add_argument("--reweighting", type = str, help = 'Method to be used for samples weights reweighting.')
    
    # Predict #################################################################################################################################################
    
    parser.add_argument("--tile_name", type = str, help = 'Path to the tile on which to run the prediction.')
    parser.add_argument("--clip", type = str2bool, default = 'true', help = 'Whether to clip AGBD values to the [0, 500] range.')
    parser.add_argument('--output_path', type = str, help = 'Path to the folder where predictions should be saved.')

    # ensemble
    parser.add_argument("--n_models", type = int, help = 'Number of models to train as an ensemble.')
    parser.add_argument('--patch_size', help = 'Size of the patches to extract, in pixels.', nargs = 2, type = int, default = [25, 25])

    return parser


def check_args(args) :

    valid = True

    # Check that only one of the ft_... flags is set to True
    if args.lc :
        if sum([args.ft_onehot, args.ft_cat2vec, args.ft_sincos]) == 1: 
            valid = True
        else:
            valid = False
            print("More than one is True or none is True.")
    
    # Check that if loss is GNLL, then _gaussian needs to be in arch
    if args.loss_fn == 'GNLL' and ('gaussian' not in args.arch) : 
        valid = False
        print("If loss function is GNLL, then architecture must be gaussian.")
    # GaussianNLL reads the mean from channel 0 and the log-variance from channel 1
    if args.loss_fn == 'GNLL' and args.num_outputs != 2 :
        valid = False
        print(f"GNLL needs --num_outputs 2 (mean + log-variance), got {args.num_outputs}.")
    
    # Check that if aspect or slope or dem are true, then topo must be true
    if (args.aspect or args.slope or args.dem) and not args.topo:
        valid = False
        print("If aspect or slope or dem are true, then topo must be true.")

    # Check that if s2_day or s2_doy are true, then s2_dates must be true
    if (args.s2_day or args.s2_doy) and not args.s2_dates:
        valid = False
        print("If s2_day or s2_doy are true, then s2_dates must be true.")

    # Check residuals
    if args.residuals and not (args.res_film or args.res_in):
        valid = False
        print("If residuals is true, then either res_film or res_in needs to be true.")
    if args.res_in and not (args.res_in_central or args.res_in_patch):
        valid = False
        print("If res_in is true, then either res_in_central or res_in_patch needs to be true.")

    # Check patch sizes
    if args.patch_size[0] != args.patch_size[1]:
        valid = False
        print("Patch size must be square.")
    if args.rf_matches_patch and (args.arch != 'nico' or args.patch_size[0] % 2 == 0):
        valid = False
        print("--rf_matches_patch requires --arch nico and an odd patch size.")

    # Smearing only makes sense with the log target transform
    if args.smearing and not args.log_transform:
        valid = False
        print("--smearing requires --log_transform true.")

    # RankSim: needs the nico latents hook and at least 2 hidden layers (sepconv blocks)
    if args.ranksim :
        if args.predict != 'agbd':
            valid = False
            print("RankSim is only supported when --predict is 'agbd'.")
        if not args.arch.startswith('nico'):
            valid = False
            print("RankSim is currently only wired for the nico / nico_gaussian architectures.")
        if args.hl:
            valid = False
            print("Do not combine RankSim with HL-Gaussian in this setup.")

    # Balanced MSE: scalar-output regression loss, incompatible with the histogram head
    if args.balanced_mse :
        if args.predict != 'agbd':
            valid = False
            print("Balanced MSE is only supported when --predict is 'agbd'.")
        if args.hl:
            valid = False
            print("Do not combine Balanced MSE with HL-Gaussian.")
        if args.lds:
            valid = False
            print("Balanced MSE ignores the per-sample LDS weights; do not combine --lds with --balanced_mse.")

    # FDS: needs the nico feature/head hooks, raw AGB bins, and center-pixel supervision
    if args.fds :
        if args.predict != 'agbd':
            valid = False
            print("FDS is only supported when --predict is 'agbd'.")
        if not args.arch.startswith('nico'):
            valid = False
            print("FDS is currently only wired for the nico / nico_gaussian architectures.")
        if args.crop:
            valid = False
            print("FDS is not compatible with --crop (it needs a fixed center pixel).")
        if args.returns != 'dense':
            valid = False
            print("FDS requires --returns dense.")
        if args.log_transform:
            valid = False
            print("FDS bins on raw AGB; do not combine with --log_transform in this setup.")

    # HL-Gaussian: K-bin output head; incompatible with scalar-output techniques
    if args.hl :
        if args.predict != 'agbd':
            valid = False
            print("HL-Gaussian is only supported when --predict is 'agbd'.")
        if args.num_outputs != args.hl_bins:
            valid = False
            print(f"For HL-Gaussian, --num_outputs ({args.num_outputs}) must equal --hl_bins ({args.hl_bins}).")
        if args.log_transform or args.fds or args.lds:
            valid = False
            print("HL-Gaussian replaces the scalar head; do not combine it with --log_transform, --fds or --lds.")

    # Quantile regression: K-quantile output head; incompatible with other output heads/losses
    if args.quantile :
        qs = args.quantiles
        if args.predict != 'agbd':
            valid = False
            print("Quantile regression is only supported when --predict is 'agbd'.")
        if args.num_outputs != len(qs) + 1:
            valid = False
            print(f"For quantile regression, --num_outputs ({args.num_outputs}) must equal 1 (mean head) + the number of --quantiles ({len(qs)}).")
        if not all(0 < q < 1 for q in qs) or any(b <= a for a, b in zip(qs[:-1], qs[1:])):
            valid = False
            print(f"--quantiles must be strictly increasing and in (0, 1), got {qs}.")
        if args.hl or args.balanced_mse or args.loss_fn == 'GNLL':
            valid = False
            print("Quantile regression uses its own output layout; do not combine it with --hl, --balanced_mse or --loss_fn GNLL.")
        # LDS is fine: its weights only reach the mean head. Oversampling changes the data every
        # head sees, which would shift the quantiles towards the oversampled (high-AGB) bins.
        if args.oversampling:
            valid = False
            print("--oversampling biases the quantile heads (they would no longer be calibrated); use --lds instead, which only reweights the mean head.")
        if args.qr_weight <= 0:
            valid = False
            print(f"--qr_weight must be > 0, got {args.qr_weight}.")

    # Check the BIOMASS options
    bm_on = args.bm_subset != 'none' or args.bm_inputs or args.aux_targets
    if bm_on and not args.bm_dir:
        valid = False
        print("--bm_subset / --bm_inputs / --aux_targets need --bm_dir (the BIOMASS footprint files).")
    if args.bm_subset != 'none' and args.oversampling:
        valid = False
        print("--bm_subset is not compatible with --oversampling (both rewrite the per-tile row index).")
    if args.aux_targets :
        if len(args.aux_weights) != len(args.aux_targets):
            valid = False
            print(f"--aux_weights ({args.aux_weights}) must give one weight per --aux_targets ({args.aux_targets}).")
        if args.num_outputs != 1 + len(args.aux_targets):
            valid = False
            print(f"With auxiliary heads, --num_outputs ({args.num_outputs}) must equal 1 + len(--aux_targets) ({len(args.aux_targets)}).")
        if args.predict != 'agbd':
            valid = False
            print("Auxiliary heads are only supported when --predict is 'agbd'.")
        if args.quantile or args.hl or args.balanced_mse or args.fds or args.sim_dist or args.loss_fn == 'GNLL':
            valid = False
            print("Auxiliary heads use their own output layout; do not combine with --quantile, --hl, --balanced_mse, --fds, --sim_dist or --loss_fn GNLL.")
        if len(set(args.aux_targets)) != len(args.aux_targets):
            valid = False
            print(f"--aux_targets has duplicates: {args.aux_targets}.")
    # A layer must never be both an input and a target: the head could just copy the input
    if 'bm_fh' in args.aux_targets and 'fh' in args.bm_inputs:
        valid = False
        print("BIOMASS forest height cannot be both an input (--bm_inputs fh) and a target (--aux_targets bm_fh).")

    # Check LDS: requires raw AGB labels (integer binning over [0, 500])
    if args.slope_weights and args.balanced_mse :
        valid = False
        print("Balanced MSE ignores per-sample weights; do not combine --slope_weights with --balanced_mse.")

    if args.lds :
        if args.lds_reweight not in ['sqrt_inv', 'inv']:
            valid = False
            print(f"Invalid --lds_reweight: {args.lds_reweight}. Must be 'sqrt_inv' or 'inv'.")
        if args.predict != 'agbd':
            valid = False
            print("LDS is only supported when --predict is 'agbd'.")
        if args.norm:
            valid = False
            print("LDS requires --norm false (binning is done on raw AGB values).")
        if args.log_transform:
            valid = False
            print("LDS is not compatible with --log_transform (binning is done on raw AGB values).")
    
    # Check that only one of the quality and balanced and pl_only flags is set to True
    #if sum([args.quality, args.balanced, args.pl_only]) != 1: 
    #    valid = False
    #    print("More than one is True or none is True.")

    return valid