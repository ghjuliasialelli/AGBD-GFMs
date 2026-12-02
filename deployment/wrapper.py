""" 

Definition of the Model() Module, which is the wrapper module for all models.

"""

import os
import numpy as np
import torch
import pytorch_lightning as pl
from loss import TrainLoss, RMSE, JSD, MacroF1, HLGaussian, BalancedMSE, MeanQuantileLoss, MultiTaskLoss
from ranksim import batchwise_ranking_regularizer
from torch.nn import MSELoss
from torchmetrics.image import SpatialCorrelationCoefficient as SCC
from torchmetrics.clustering import NormalizedMutualInfoScore as MI
import torch.nn.functional as F

class Model(pl.LightningModule):

    def __init__(self, model, lr, step_size, gamma, patch_size, downsample, loss_fn,
                l2 = 0.0, crop = False, sim_dist = False,
                similarity = 'N/A', similarity_weight = 1.0, SCC_ws = 8, SCC_softmax = False,
                log_transform = False, sigreg_lambda = 0.0, predict = 'agbd',
                lds = False, lds_weights = None, smearing = False,
                fds = False, fds_module = None, fds_start_update = 0,
                hl = False, hl_bins = 100, hl_vmin = 0.0, hl_vmax = 500.0, hl_sigma_factor = 2.0,
                ranksim = False, ranksim_weight = 1.0, ranksim_lambda = 2.0,
                balanced_mse = False, bmc_init_sigma = 1.0, bmc_sigma_lr = 0.01,
                quantile = False, quantiles = (0.1, 0.5, 0.9), qr_sort = True, qr_weight = 1.0,
                aux_targets = (), aux_weights = (), aux_stats = (),
                slope_weights = False, slope_table = None, slope_metrics = False):
        """
        Initialize the Model() class.

        Args:
        - model (nn.Module): the model to train
        - lr (float): the learning rate
        - step_size (int): the step size for the learning rate scheduler
        - gamma (float): the gamma for the learning rate scheduler
        - patch_size (tuple): the size of the patches
        - downsample (bool): whether to downsample the images
        - loss_fn (str): the loss function to use
        - l2 (float): the L2 regularization parameter
        - crop (bool): whether to crop the images

        Returns:
        - None
        """
        
        super().__init__()
        self.model = model
        self.num_outputs = model.num_outputs
        self.lr = lr
        self.step_size = step_size
        self.gamma = gamma
        self.best_val_rmse = np.inf
        self.l2 = l2
        self.crop = crop
        self.loss_fn = loss_fn
        self.log_transform = log_transform
        # Duan smearing bias correction for the log-target back-transform
        self.smearing = smearing
        self.sigreg_lambda = sigreg_lambda
        self.predict = predict

        # Slope weights: per-sample loss weight from the footprint's DEM slope (deg), looked up in
        # a (upper bin edges, weights) table. The dataset appends the slope as the batch's last
        # element; it is also used to log val/test metrics stratified by slope.
        self.slope_weights = slope_weights
        self.slope_return = slope_weights or slope_metrics      # dataset appends the slope
        if self.slope_weights:
            assert slope_table is not None, "--slope_weights is enabled but no slope table was provided."
            edges, sw = slope_table
            self.register_buffer('slope_edges', torch.as_tensor(edges, dtype = torch.float))
            self.register_buffer('slope_w', torch.as_tensor(sw, dtype = torch.float))
            assert self.slope_w.shape[0] == self.slope_edges.shape[0] + 1

        # Label Distribution Smoothing: per-bin loss weights (length 500, bin i = [i, i+1))
        self.lds = lds
        if self.lds:
            assert lds_weights is not None, "LDS is enabled but no lds_weights tensor was provided."
            # Register as a buffer so it is moved to the correct device with the module
            self.register_buffer('lds_weights', lds_weights)
            self.lds_n_bins = lds_weights.shape[0]

        # Feature Distribution Smoothing: train-only center-pixel feature calibration.
        # NOTE: per-bin statistics are accumulated per-rank; assumes single-GPU training
        # (the reference aef.sh uses one GPU). For DDP the epoch stats would need all-reduce.
        self.fds = fds
        self.fds_start_update = fds_start_update
        if self.fds:
            assert fds_module is not None, "FDS is enabled but no fds_module was provided."
            self.fds_module = fds_module       # registered as a submodule (buffers move/checkpoint with the model)

        # RankSim: ranking-similarity regularizer on the center-pixel features
        self.ranksim = ranksim
        self.ranksim_weight = ranksim_weight
        self.ranksim_lambda = ranksim_lambda

        # These need the penultimate feature map returned by the body (quantile regression:
        # to measure how hard each loss term pushes the shared features, see training_step)
        if self.fds or self.ranksim or quantile:
            self.model.enable_latents(True)

        # Similarity loss parameters
        self.sim_dist = sim_dist
        self.similarity = similarity
        self.similarity_weight = similarity_weight
        self.SCC_ws = SCC_ws
        self.SCC_softmax = SCC_softmax


        # Define the similarity loss
        if self.sim_dist :
            if similarity == 'N/A': raise ValueError('Similarity loss is enabled but similarity is not defined.')
            elif similarity == "SCC" : # bounded between 0 and 1, higher is better
                assert np.sign(similarity_weight) == -1, 'With the SCC, higher is better, so the similarity weight should be negative.'
                self.SimilarityLoss = SCC(window_size = self.SCC_ws)
            elif similarity == "JS" : # bounded between 0 and 1, lower is better
                assert np.sign(similarity_weight) == 1, 'With the JS, lower is better, so the similarity weight should be positive.'
                self.SimilarityLoss = JSD()
            elif similarity == "MI" :
                raise NotImplemented(f'Similarity loss {similarity} is not implemented.')
                self.SimilarityLoss = MI() # bounded between 0 and 1, higher is better
                # TODO this is supposed to be for clustering, not for regression, so it might not make sense
                # maybe do something like are they in the same bin, but then would need to align the distributions somehow
                assert np.sign(similarity_weight) == -1, 'With the MI, higher is better, so the similarity weight should be negative.'
            elif similarity == "KL" :
                raise NotImplemented(f'Similarity loss {similarity} is not implemented.')
                self.SimilarityLoss = KL() # unbounded, lower is better
                assert np.sign(similarity_weight) == 1, 'With the KL, lower is better, so the similarity weight should be positive.'
            else: raise NotImplemented(f'Similarity loss {similarity} is not implemented.')
        else: self.SimilarityLoss = None

        # With downsampling, we go from 10m per pixel to 50m per pixel
        if self.crop and downsample: raise Exception('Downsampling and cropping are not compatible.')
        if self.model.returns == 'pixel' : self.center_x, self.center_y = 0, 0
        else:
            if downsample: self.center_x, self.center_y = int(patch_size[0] // 5) // 2, int(patch_size[0] // 5) // 2
            else: self.center_x, self.center_y = int(patch_size[0] // 2), int(patch_size[0] // 2)
        
        # Placeholders for val/test preds/labels/biomes
        self.val_preds, self.test_preds = [], []
        self.val_labels, self.test_labels = [], []
        self.val_biomes, self.test_biomes = [], []
        self.val_slopes, self.test_slopes = [], []

        if self.sigreg_lambda > 0.0 :
            self.val_latents = []
            self.test_latents = []

        # HL-Gaussian (histogram loss): the model outputs hl_bins logits; train with
        # cross-entropy against Gaussian soft targets, evaluate on the expected value.
        self.hl = hl
        if self.hl:
            assert self.predict == 'agbd', "HL-Gaussian is only supported for agbd."
            assert self.num_outputs == hl_bins, f"For HL-Gaussian, num_outputs ({self.num_outputs}) must equal hl_bins ({hl_bins})."
            self.hl_loss = HLGaussian(n_bins = hl_bins, vmin = hl_vmin, vmax = hl_vmax, sigma_factor = hl_sigma_factor)

        # Balanced MSE (BMC): closed-form reweighted MSE with a learnable noise scale
        self.balanced_mse = balanced_mse
        self.bmc_sigma_lr = bmc_sigma_lr
        if self.balanced_mse:
            assert self.predict == 'agbd', "Balanced MSE is only supported for agbd."
            self.bmc = BalancedMSE(init_noise_sigma = bmc_init_sigma)

        # Quantile regression: channel 0 is the mean head (loss_fn + LDS weights, used for RMSE
        # and checkpoint selection), channels 1..K are the quantiles (unweighted pinball loss).
        self.quantile = quantile
        if self.quantile:
            assert self.predict == 'agbd', "Quantile regression is only supported for agbd."
            assert self.num_outputs == len(quantiles) + 1, f"For quantile regression, num_outputs ({self.num_outputs}) must equal 1 (mean) + the number of quantiles ({len(quantiles)})."
            self.mq_loss = MeanQuantileLoss(TrainLoss(num_outputs = 1, loss_fn = self.loss_fn, target = self.predict),
                                            quantiles = quantiles, sort = qr_sort, qr_weight = qr_weight)
            self.qr_loss = self.mq_loss.qr
            self.val_qpreds, self.test_qpreds = [], []

        # Auxiliary regression heads (e.g. RH98, BIOMASS FH): channel 0 = AGBD (loss_fn + LDS weights,
        # RMSE and checkpointing unchanged), channels 1..K = normalised aux targets (masked MSE).
        # aux_stats = [(mean, std)] per target, to report the aux RMSE in physical units.
        self.aux_targets = list(aux_targets)
        self.aux = len(self.aux_targets) > 0
        if self.aux:
            assert self.predict == 'agbd', "Auxiliary heads are only supported for agbd."
            assert self.num_outputs == 1 + len(self.aux_targets), f"With auxiliary heads, num_outputs ({self.num_outputs}) must equal 1 + {len(self.aux_targets)}."
            assert len(aux_weights) == len(aux_stats) == len(self.aux_targets)
            assert not (self.hl or self.quantile or self.balanced_mse or self.fds or self.sim_dist or self.crop), \
                "Auxiliary heads are not compatible with --hl / --quantile / --balanced_mse / --fds / --sim_dist / --crop."
            self.mt_loss = MultiTaskLoss(TrainLoss(num_outputs = 1, loss_fn = self.loss_fn, target = self.predict), aux_weights)
            self.aux_stats = [(float(m), float(sd)) for m, sd in aux_stats]
            self.val_aux, self.test_aux = [], []        # list of (preds (B, K), labels (B, K))

        # Loss function
        if self.aux:
            self.TrainLoss = self.mt_loss
        elif self.hl:
            self.TrainLoss = self.hl_loss
        elif self.quantile:
            self.TrainLoss = self.mq_loss
        elif self.balanced_mse:
            self.TrainLoss = self.bmc
        else:
            self.TrainLoss = TrainLoss(num_outputs = self.num_outputs, loss_fn = self.loss_fn, target = self.predict)
        if self.predict == 'biome' : self.metric, self.ValLoss = 'f1', MacroF1(num_classes = self.num_outputs)
        else: self.metric, self.ValLoss = 'rmse', RMSE()


    def compute_sigreg(self, x, global_step, num_slices=64):
        """
        Official SIGReg implementation for single GPU based on Algorithm 1.
        x: (N, K) tensor (Latents flattened to Batch*H*W, Channels)
        global_step: current training step for synchronized slice sampling
        """

        B, C, H, W = x.shape
        # x_flat shape: (B * H * W, C) -> (N, K) in Algorithm 1
        x = x.permute(0, 2, 3, 1).reshape(-1, C)
        dev = dict(device=x.device)
        
        # 1. Slice sampling (Fixed per step for stability)
        g = torch.Generator(**dev)
        g.manual_seed(global_step)
        proj_shape = (x.size(1), num_slices)
        A = torch.randn(proj_shape, generator=g, **dev)
        A /= A.norm(p=2, dim=0) # Normalize to unit sphere

        # 2. Epps-Pulley integration points
        # Creates 17 points between -5 and 5
        t = torch.linspace(-5, 5, 17, **dev)
        
        # 3. Theoretical Characteristic Function (CF) for N(0, 1)
        exp_f = torch.exp(-0.5 * t**2)
        
        # 4. Empirical CF
        # (N, M) @ (M, num_slices) -> (N, num_slices)
        # Then unsqueeze and multiply by t -> (N, num_slices, 17)
        x_t = (x @ A).unsqueeze(2) * t 
        
        # Calculate ECF using complex exponentials: exp(i * x_t)
        ecf = (1j * x_t).exp().mean(0) # Mean across the batch N
        
        # 5. Weighted L2 distance
        # Matching the empirical distribution to the Gaussian target
        err = (ecf - exp_f).abs().square().mul(exp_f)
        
        # 6. Numerical Integration (Trapezoidal rule)
        # N = x.size(0) here since world_size is 1
        N = x.size(0)
        T = torch.trapz(err, t, dim=1) * N
        
        return T.mean() # Return scalar loss
    
    def center_prediction(self, predictions):
        """
        Reduce the (B, C, H, W) model output to the point prediction at the GT location.
        Returns (point, qpreds): point is (B,) (or the untouched output for biome), and qpreds
        is the (B, K) rearranged quantiles (channels 1..K) at the GT location for quantile
        regression, else None.
        """
        qpreds = None
        if isinstance(self.center_x, int) :
            # HL-Gaussian: take all bin logits at the center, reduce to the expected value
            if self.hl: predictions = self.hl_loss.expectation(predictions[:, :, self.center_x, self.center_y])
            # Quantile regression: the point estimate is the mean head, keep the K quantiles too
            elif self.quantile:
                center = predictions[:, :, self.center_x, self.center_y]
                predictions, qpreds = center[:, 0], self.qr_loss.rearrange(center[:, 1:])
            elif self.predict != 'biome': predictions = predictions[:, 0, self.center_x, self.center_y]
        elif self.quantile: # the GT is different for each sample in the batch
            idx = torch.arange(predictions.shape[0], device = predictions.device)
            center = predictions[idx, :, torch.as_tensor(self.center_x), torch.as_tensor(self.center_y)]
            predictions, qpreds = center[:, 0], self.qr_loss.rearrange(center[:, 1:])
        else: # the GT is different for each sample in the batch
            placeholder = torch.zeros(predictions.shape[0]).to(self.device)
            for i, x, y in zip(range(predictions.shape[0]), self.center_x, self.center_y) :
                placeholder[i] = predictions[i, 0, x, y]
            predictions = placeholder
        return predictions, qpreds

    def log_quantile_metrics(self, split, qpreds, labels, point):
        """
        Calibration of the predicted quantiles on `split` ('val' or 'test'), in the same units
        as the RMSE (i.e. after the log back-transform, if any). For each level tau, coverage =
        fraction of labels <= q_tau, which should be ~tau. For the outermost pair of levels,
        the central interval's coverage (should be ~tau_hi - tau_lo) and mean width, overall
        and per AGB bin, with n alongside.
        """
        taus = self.qr_loss.taus.cpu()
        labels = labels.unsqueeze(1)                                                        # (N, 1)
        u = labels - qpreds                                                                 # (N, K)
        pinball = torch.maximum(taus * u, (taus - 1) * u).mean(dim = 0)                    # (K,)
        coverage = (labels <= qpreds).float().mean(dim = 0)                                 # (K,)
        for k, tau in enumerate(taus.tolist()):
            self.log_dict({f'quantile/{split}_coverage_q{tau:g}': coverage[k].to(self.device),
                           f'quantile/{split}_pinball_q{tau:g}': pinball[k].to(self.device)}, sync_dist = True)
        self.log_dict({f'quantile/{split}_pinball': pinball.sum().to(self.device)}, sync_dist = True)
        # How far the mean head sits above the median head (> 0 expected: AGB is right-skewed)
        is_median = torch.isclose(taus, torch.tensor(0.5))
        if is_median.any():
            gap = (point - qpreds[:, int(is_median.nonzero()[0])]).mean()
            self.log_dict({f'quantile/{split}_mean_minus_median': gap.to(self.device)}, sync_dist = True)
        if len(taus) < 2: return

        lo, hi = qpreds[:, 0], qpreds[:, -1]
        labels = labels.squeeze(1)
        inside = ((lo <= labels) & (labels <= hi)).float()
        name = f'{taus[0].item():g}-{taus[-1].item():g}'
        self.log_dict({f'quantile/{split}_interval_{name}_coverage': inside.mean().to(self.device),
                       f'quantile/{split}_interval_{name}_width': (hi - lo).mean().to(self.device)}, sync_dist = True)
        bins = np.arange(0, 501, 50)
        for lb, ub in zip(bins[:-1], bins[1:]):
            mask = (lb <= labels) & (labels < ub)
            if mask.sum() == 0 : continue
            self.log_dict({f'quantile_binned/{split}_interval_coverage_{lb}-{ub}': inside[mask].mean().to(self.device),
                           f'quantile_binned/{split}_interval_width_{lb}-{ub}': (hi - lo)[mask].mean().to(self.device)}, sync_dist = True)

    def log_extra_metrics(self, split, preds, labels):
        """
        AGBD bias (mean of pred - label) and R2 overall, and RMSE / bias / n in the coarse bins
        0-50 / 50-150 / 150-300 / >300 Mg/ha used by the BIOMASS experiments. preds: (N, 1), labels: (N,).
        """
        p = preds[:, 0].double(); y = labels.double()
        r2 = 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum().clamp(min = 1e-12)
        self.log_dict({f'extra/{split}_bias': (p - y).mean().float().to(self.device),
                       f'extra/{split}_r2': r2.float().to(self.device),
                       f'extra/{split}_n': torch.tensor(float(len(y)), device = self.device)}, sync_dist = True)
        for lb, ub in ((0, 50), (50, 150), (150, 300), (300, np.inf)):
            m = (lb <= y) & (y < ub)
            if m.sum() == 0: continue
            d = p[m] - y[m]
            name = f'{lb}-{ub}' if np.isfinite(ub) else f'{lb}+'
            self.log_dict({f'bins4/{split}_rmse_{name}': d.pow(2).mean().sqrt().float().to(self.device),
                           f'bins4/{split}_bias_{name}': d.mean().float().to(self.device),
                           f'bins4/{split}_n_{name}': torch.tensor(float(m.sum()), device = self.device)}, sync_dist = True)

    def log_aux_metrics(self, split, store):
        """ RMSE, bias and n of each auxiliary head, in physical units, over non-missing labels. """
        if len(store) == 0: return
        preds = torch.cat([p for p, _ in store]).double(); labels = torch.cat([y for _, y in store]).double()
        for k, (name, (mean, std)) in enumerate(zip(self.aux_targets, self.aux_stats)):
            ok = torch.isfinite(labels[:, k])
            if ok.sum() == 0: continue
            d = (preds[ok, k] - labels[ok, k]) * std          # (pred*std+mean) - (y*std+mean)
            self.log_dict({f'aux/{split}_{name}_rmse': d.pow(2).mean().sqrt().float().to(self.device),
                           f'aux/{split}_{name}_bias': d.mean().float().to(self.device),
                           f'aux/{split}_{name}_n': torch.tensor(float(ok.sum()), device = self.device)}, sync_dist = True)

    def training_step(self, batch, batch_idx):

        # Parse the batch (the slope is always the last element, so strip it first)
        if self.slope_return: batch, slopes = batch[:-1], batch[-1]
        if self.crop: batch, (self.center_x, self.center_y) = batch[:-2], batch[-2:]
        if self.sim_dist: batch, ch = batch[:-1], batch[-1]

        # Get the model predictions
        images, biomes, labels = batch
        if self.aux: full_labels, labels = labels, labels[:, 0]     # (B, 1 + K) -> AGBD (B,) for everything else
        predictions = self.model(images)
        if isinstance(predictions, tuple) : predictions, latents = predictions
                
        # Compare the CH distribution with the predictions' distribution
        if self.sim_dist: 
            if self.similarity in ['SCC', 'JS'] :
                preds, target = predictions[:, 0, :, :], ch
                if self.SCC_softmax :
                    N, W, H = preds.shape
                    preds = torch.softmax(preds.view(N, -1), dim=1).view(N, W, H) + 1e-8
                    target = torch.softmax(target.view(N, -1), dim=1).view(N, W, H) + 1e-8
            sim = self.SimilarityLoss(preds = preds, target = target)
            # check that it's not NaN or inf
            if torch.isnan(sim).any() or torch.isinf(sim).any(): raise Exception(f'Similarity loss is NaN or inf: {sim}')

        # Get the prediction at ground truth (GT) location
        if self.fds and self.predict != 'biome' and isinstance(self.center_x, int):
            # FDS: calibrate the center-pixel feature and re-predict the center from it
            center_feat = latents[:, :, self.center_x, self.center_y]                    # (B, C)
            bins = labels.long().clamp(0, self.fds_module.n_bins - 1)
            self.fds_module.accumulate(center_feat.detach(), bins)                       # uncalibrated stats for the running update
            center_feat = self.fds_module.smooth(center_feat, bins, self.current_epoch)  # train-only calibration (no-op until stats are ready)
            predictions = self.model.apply_head(center_feat[:, :, None, None])[:, :, 0, 0]  # (B, out)
        elif isinstance(self.center_x, int) :
            if self.predict != 'biome': predictions = predictions[:, :, self.center_x, self.center_y]
        else: # the GT is different for each sample in the batch
            placeholder = torch.zeros((predictions.shape[0], predictions.shape[1])).to(self.device)
            for i, x, y in zip(range(predictions.shape[0]), self.center_x, self.center_y) :
                placeholder[i, :] = predictions[i, :, x, y]
            predictions = placeholder

        # Label Distribution Smoothing: per-sample loss weights from the label's AGB bin
        if self.lds:
            bin_idx = labels.long().clamp(0, self.lds_n_bins - 1)
            weights = self.lds_weights[bin_idx]
        else:
            weights = 1
        if self.slope_weights: weights = weights * self.slope_weight(slopes)

        # Return the loss
        if self.sim_dist: # compare the CH distribution with the predictions' distribution
            loss = self.TrainLoss(predictions, labels, weights) + self.similarity_weight * sim
        elif self.aux: loss = self.TrainLoss(predictions, full_labels, weights)
        else: loss = self.TrainLoss(predictions, labels, weights)

        if self.sigreg_lambda > 0.0 : loss = (1 - self.sigreg_lambda) * loss + self.sigreg_lambda * self.compute_sigreg(latents, self.global_step)

        # RankSim: align feature-similarity ranking with label-similarity ranking on the center features
        if self.ranksim and isinstance(self.center_x, int):
            center_feat = latents[:, :, self.center_x, self.center_y]
            reg = batchwise_ranking_regularizer(center_feat, labels, self.ranksim_lambda)
            loss = loss + self.ranksim_weight * reg

        # Log the train RMSE every 500 batches
        if batch_idx % 500 == 0:
            # For HL-Gaussian the metric is computed on the expected value of the histogram
            metric_preds = self.hl_loss.expectation(predictions).unsqueeze(1) if self.hl else predictions
            self.log(f'train/{self.predict}_{self.metric}', self.ValLoss.to(predictions.device)(metric_preds, labels).to(self.device), sync_dist = True)
            self.log('train/loss', loss.to(self.device), sync_dist = True)
            if self.aux:
                main_term, aux_terms = self.mt_loss.last
                self.log('train/main_loss', main_term.detach().to(self.device), sync_dist = True)
                for name, term in zip(self.aux_targets, aux_terms):
                    self.log(f'train/aux_{name}_mse', term.detach().to(self.device), sync_dist = True)
            if self.quantile:
                mean_term, qr_term = self.mq_loss.last
                self.log('train/mean_loss', mean_term.detach().to(self.device), sync_dist = True)
                self.log('train/pinball', qr_term.detach().to(self.device), sync_dist = True)
                # Gradient each term sends into the shared features (everything upstream of the
                # output layer). qr_balance_weight = the --qr_weight at which both push equally
                # hard; qr_grad_ratio = the current push of the quantile term relative to the mean
                # term (1 = balanced); qr_grad_cos < 0 means the two terms pull the features apart.
                g_m = torch.autograd.grad(mean_term, latents, retain_graph = True)[0].flatten()
                g_q = torch.autograd.grad(qr_term, latents, retain_graph = True)[0].flatten()
                n_m, n_q = g_m.norm(), g_q.norm()
                self.log('train/qr_balance_weight', (n_m / (n_q + 1e-12)).detach(), sync_dist = True)
                self.log('train/qr_grad_ratio', (self.mq_loss.qr_weight * n_q / (n_m + 1e-12)).detach(), sync_dist = True)
                self.log('train/qr_grad_cos', F.cosine_similarity(g_m, g_q, dim = 0).detach(), sync_dist = True)

        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx = None):

        if self.slope_return:
            batch, slopes = batch[:-1], batch[-1]
            (self.val_slopes if dataloader_idx in (None, 0) else self.test_slopes).append(slopes.detach().cpu())
        if self.crop: batch, (self.center_x, self.center_y) = batch[:-2], batch[-2:]
        if self.sim_dist: batch, _ = batch[:-1], batch[-1]

        # Ordinary validation
        if dataloader_idx == None or dataloader_idx == 0:
            
            # Get predictions
            images, biomes, labels = batch
            predictions = self.model(images)
            if isinstance(predictions, tuple) : predictions, latents = predictions

            # Log untransform is deferred to on_validation_epoch_end (so the Duan
            # smearing factor can be estimated in log space before back-transforming).

            # Auxiliary heads: keep their center predictions and labels, then carry on with AGBD only
            if self.aux:
                self.val_aux.append((predictions[:, 1:, self.center_x, self.center_y].detach().cpu(), labels[:, 1:].detach().cpu()))
                labels = labels[:, 0]

            # Get the prediction at ground truth (GT) location
            predictions, qpreds = self.center_prediction(predictions)

            # Store the predictions, labels for the on_validation_epoch_end method
            self.val_preds.append(predictions.detach().cpu())
            if self.quantile: self.val_qpreds.append(qpreds.detach().cpu())
            self.val_labels.append(labels.detach().cpu())
            self.val_biomes.append(biomes.detach().cpu())
            if self.sigreg_lambda > 0.0 : self.val_latents.append(latents.detach().cpu())
        
        # Validation on the test set
        elif dataloader_idx == 1 :

            # Get predictions
            images, biomes, labels = batch
            predictions = self.model(images)
            if isinstance(predictions, tuple) : predictions, latents = predictions

            # Log untransform is deferred to on_validation_epoch_end (so the Duan
            # smearing factor can be estimated in log space before back-transforming).

            # Auxiliary heads: keep their center predictions and labels, then carry on with AGBD only
            if self.aux:
                self.test_aux.append((predictions[:, 1:, self.center_x, self.center_y].detach().cpu(), labels[:, 1:].detach().cpu()))
                labels = labels[:, 0]

            # Get the prediction at ground truth (GT) location
            predictions, qpreds = self.center_prediction(predictions)

            # Store the predictions, labels for the on_validation_epoch_end method
            self.test_preds.append(predictions.detach().cpu())
            if self.quantile: self.test_qpreds.append(qpreds.detach().cpu())
            self.test_labels.append(labels.detach().cpu())
            self.test_biomes.append(biomes.detach().cpu())
            if self.sigreg_lambda > 0.0 : self.test_latents.append(latents.detach().cpu())
        
        else: raise ValueError('dataloader_idx should be 0 or 1')
    

    def on_train_epoch_end(self):
        """
        FDS: at the end of each training epoch, EMA-update the per-bin feature statistics
        and re-smooth them across bins, so the next epoch calibrates with fresh statistics.
        """
        if self.fds and self.current_epoch >= self.fds_start_update:
            self.fds_module.update_running_stats()

    def slope_weight(self, slopes):
        """Per-sample weight from the slope table; NaN slope (DEM nodata) -> weight of the first bin."""
        s = torch.nan_to_num(slopes.to(self.slope_edges.device), nan = 0.0)
        return self.slope_w[torch.bucketize(s, self.slope_edges, right = True)]

    def log_slope_metrics(self, split, preds, labels, slopes):
        """RMSE, mean error (pred - label) and n per slope class. On steep footprints GEDI AGBD is
        biased high (gedi-geoloc-exp Stage 1b), so a weighted model is EXPECTED to show a negative
        mean error there; read RMSE on flat footprints as the trustworthy metric."""
        slopes = torch.cat(slopes).to(preds.device)
        p, l = preds.reshape(-1), labels.reshape(-1)
        for name, lo, hi in (('lt10', 0, 10), ('10-20', 10, 20), ('lt20', 0, 20), ('20-30', 20, 30), ('ge30', 30, 90), ('ge20', 20, 90)):
            m = torch.isfinite(slopes) & (slopes >= lo) & (slopes < hi)
            if m.sum() == 0: continue
            d = p[m] - l[m]
            self.log_dict({f'slope/{split}_rmse_{name}': torch.sqrt(torch.mean(d ** 2)).to(self.device),
                           f'slope/{split}_me_{name}': d.mean().to(self.device),
                           f'slope/{split}_n_{name}': torch.tensor(float(m.sum()), device = self.device)}, sync_dist = True)

    def on_validation_epoch_end(self):
        """
        Calculate the overall validation RMSE and binned metrics.
        """

        # Ordinary validation #####################################################################

        # Log the validation epoch's predictions and labels
        preds = torch.cat(self.val_preds).unsqueeze(1)
        labels = torch.cat(self.val_labels)
        # Back-transform from log space. The Duan smearing factor S = mean(exp(residuals))
        # is estimated on the validation residuals (in log space) and reused for the test set.
        if self.log_transform:
            resid = labels - preds.squeeze(1)
            self._smear = torch.mean(torch.exp(resid)) if self.smearing else torch.tensor(1.0, device = preds.device)
            preds = self._smear * torch.exp(preds) - 1
            labels = torch.exp(labels) - 1
            self.log_dict({'val/smearing_factor': self._smear.to(self.device), "step": self.current_epoch}, sync_dist = True)
        # Quantiles are equivariant under the monotone back-transform, so no smearing for them
        if self.quantile:
            qpreds = torch.cat(self.val_qpreds)
            if self.log_transform: qpreds = torch.exp(qpreds) - 1
            self.log_quantile_metrics('val', qpreds, labels, preds.squeeze(1))
            self.val_qpreds = []
        val_agbd_rmse = self.ValLoss.to(preds.device)(preds, labels)
        if self.predict != 'biome': self.log_extra_metrics('val', preds, labels)
        if self.aux: self.log_aux_metrics('val', self.val_aux); self.val_aux = []
        biomes = torch.cat(self.val_biomes)
        self.log_dict({f'val/{self.predict}_{self.metric}': val_agbd_rmse.to(self.device), "step": self.current_epoch}, sync_dist = True)

        # Log the validation agbd rmse by bin
        bins = np.arange(0, 501, 50)
        for lb,ub in zip(bins[:-1], bins[1:]):
            pred, label = preds[(lb <= labels) & (labels < ub)], labels[(lb <= labels) & (labels < ub)]
            if len(pred) == 0 : continue
            rmse = self.ValLoss.to(preds.device)(pred, label)
            self.log_dict({f'binned/val_{self.metric}_{lb}-{ub}': rmse.to(self.device)}, sync_dist = True)
            # Log n alongside: the tail bins hold few samples, and an RMSE over a handful of
            # them is noise that looks identical to a real improvement.
            self.log_dict({f'binned/val_n_{lb}-{ub}': torch.tensor(float(len(pred)), device = self.device)}, sync_dist = True)
    
        # Log the validation agbd rmse by biome
        for biome in np.unique(biomes) :
            pred, label = preds[biomes == biome], labels[biomes == biome]
            if len(pred) == 0 : continue
            rmse = self.ValLoss.to(preds.device)(pred, label)
            self.log_dict({f'biomes/val_{self.metric}_{biome}': rmse.to(self.device)}, sync_dist = True)
            # Log n alongside: the tail bins hold few samples, and an RMSE over a handful of
            # them is noise that looks identical to a real improvement.
            self.log_dict({f'biomes/val_n_{biome}': torch.tensor(float(len(pred)), device = self.device)}, sync_dist = True)
        
        if self.slope_return: self.log_slope_metrics('val', preds, labels, self.val_slopes); self.val_slopes = []

        # Set the predictions and labels back to empty lists
        self.val_preds = []
        self.val_labels = []
        self.val_biomes = []

        # SIGReg loss
        if self.sigreg_lambda > 0.0 :
            latents = torch.cat(self.val_latents)
            val_sigreg_loss = self.compute_sigreg(latents, self.global_step)
            self.log_dict({'val/sigreg_loss': val_sigreg_loss.to(self.device), "step": self.current_epoch}, sync_dist = True)
            self.val_latents = []

        # Validation on the test set ##############################################################

        tested_best = False
        if not self.test_preds:
            # Test not evaluated in this validation (--test_during_fit false). Keep a copy of the best weights
            # and, at most every `test_best_every` epochs, test that copy if it changed since the last test, so a
            # run that dies early still has a test score for its best checkpoint.
            score = (1 - self.sigreg_lambda) * val_agbd_rmse + self.sigreg_lambda * val_sigreg_loss if self.sigreg_lambda > 0.0 else val_agbd_rmse
            loader = getattr(self, 'fit_test_loader', None)
            if score < self.best_val_rmse:
                self.best_val_rmse = score
                if loader is not None and not self.trainer.sanity_checking:
                    self._best_state = {k: v.detach().to('cpu', copy = True) for k, v in self.state_dict().items()}
                    self._best_at = (self.current_epoch, self.global_step)
            due = self.current_epoch - getattr(self, '_last_test_epoch', -10**9) >= getattr(self, 'test_best_every', 1)
            if loader is None or getattr(self, '_best_state', None) is None or self._best_at == getattr(self, '_tested_at', None) or not due:
                return
            self._run_test_on_best(loader)
            tested_best = True

        # Log the test set agbd rmse
        preds = torch.cat(self.test_preds).unsqueeze(1)
        labels = torch.cat(self.test_labels)
        # Back-transform from log space, reusing the smearing factor estimated on validation.
        if self.log_transform:
            smear = getattr(self, '_smear', torch.tensor(1.0, device = preds.device))
            preds = smear.to(preds.device) * torch.exp(preds) - 1
            labels = torch.exp(labels) - 1
        if self.quantile:
            qpreds = torch.cat(self.test_qpreds)
            if self.log_transform: qpreds = torch.exp(qpreds) - 1
            self.log_quantile_metrics('test', qpreds, labels, preds.squeeze(1))
            self.test_qpreds = []
        test_agbd_rmse = self.ValLoss.to(preds.device)(preds, labels)
        # --save_test_preds: overwritten at every test pass, so the file ends with the final best-checkpoint test
        path = getattr(self, 'save_test_preds_path', None)
        if path and not self.trainer.sanity_checking:
            assert self.trainer.world_size == 1, '--save_test_preds assumes one GPU (loader order = dataset order)'
            np.savez(path + '.part.npz', preds = preds.squeeze(1).float().cpu().numpy(), labels = labels.float().cpu().numpy(),
                     epoch = self.current_epoch, step = self.global_step)
            os.replace(path + '.part.npz', path)
        if self.predict != 'biome': self.log_extra_metrics('test', preds, labels)
        if self.aux: self.log_aux_metrics('test', self.test_aux); self.test_aux = []
        biomes = torch.cat(self.test_biomes)
        self.log_dict({f'test/{self.predict}_{self.metric}': test_agbd_rmse.to(self.device)}, sync_dist = True)

        # Log the test set agbd rmse by bin
        bins = np.arange(0, 501, 50)
        for lb,ub in zip(bins[:-1], bins[1:]):
            pred, label = preds[(lb <= labels) & (labels < ub)], labels[(lb <= labels) & (labels < ub)]
            if len(pred) == 0 : continue
            rmse = self.ValLoss.to(preds.device)(pred, label)
            self.log_dict({f'binned/test_{self.metric}_{lb}-{ub}': rmse.to(self.device)}, sync_dist=True)
            # Log n alongside: the tail bins hold few samples, and an RMSE over a handful of
            # them is noise that looks identical to a real improvement.
            self.log_dict({f'binned/test_n_{lb}-{ub}': torch.tensor(float(len(pred)), device = self.device)}, sync_dist = True)
    
        # Log the test set agbd rmse by biome
        for biome in np.unique(biomes) :
            pred, label = preds[biomes == biome], labels[biomes == biome]
            if len(pred) == 0 : continue
            rmse = self.ValLoss.to(preds.device)(pred, label)
            self.log_dict({f'biomes/test_{self.metric}_{biome}': rmse.to(self.device)}, sync_dist = True)
            # Log n alongside: the tail bins hold few samples, and an RMSE over a handful of
            # them is noise that looks identical to a real improvement.
            self.log_dict({f'biomes/test_n_{biome}': torch.tensor(float(len(pred)), device = self.device)}, sync_dist = True)

        if self.slope_return: self.log_slope_metrics('test', preds, labels, self.test_slopes); self.test_slopes = []

        # Set the predictions and labels back to empty lists
        self.test_labels = []
        self.test_preds = []
        self.test_biomes = []

        # SIGReg loss
        if self.sigreg_lambda > 0.0 :
            latents = torch.cat(self.test_latents)
            sigreg_loss = self.compute_sigreg(latents, self.global_step)
            self.log_dict({'test/sigreg_loss': sigreg_loss.to(self.device), "step": self.current_epoch}, sync_dist = True)
            self.test_latents = []

        #########################################
        # Keep track of the best overall
        if self.sigreg_lambda > 0.0 : 
            val_loss = (1 - self.sigreg_lambda) * val_agbd_rmse + self.sigreg_lambda * val_sigreg_loss
            if val_loss < self.best_val_rmse:
                self.best_val_rmse = val_loss
                self.log_dict({'best_test_sigreg': val_loss.to(self.device)}, sync_dist = True)
        else:
            if tested_best:
                # the test above was of the best checkpoint (possibly from an earlier epoch: test/best_epoch)
                self.log_dict({f'best_test_{self.metric}': test_agbd_rmse.to(self.device),
                               'test/best_epoch': torch.tensor(float(self._best_at[0]), device = self.device)}, sync_dist = True)
            elif val_agbd_rmse < self.best_val_rmse:
                self.best_val_rmse = val_agbd_rmse
                self.log_dict({f'best_test_{self.metric}': test_agbd_rmse.to(self.device)}, sync_dist = True)
    
    
    def _run_test_on_best(self, loader):
        """Evaluate the test loader with the best weights so far (swapped in, then restored), through
        validation_step(dataloader_idx = 1), so the test lists and metrics are filled exactly as when test
        runs as a second validation loader. Honours limit_val_batches (smoke tests)."""
        live = {k: v.detach().clone() for k, v in self.state_dict().items()}
        self.load_state_dict(self._best_state)
        was_training = self.training; self.eval()
        lim = self.trainer.limit_val_batches
        n = len(loader) if isinstance(lim, float) and lim == 1.0 else (int(lim) if isinstance(lim, int) else max(1, int(lim * len(loader))))
        with torch.no_grad(), self.trainer.precision_plugin.val_step_context():
            for i, batch in enumerate(loader):
                if i >= n: break
                self.validation_step(self.transfer_batch_to_device(batch, self.device, 1), i, dataloader_idx = 1)
        self.load_state_dict(live)
        if was_training: self.train()
        self._tested_at, self._last_test_epoch = self._best_at, self.current_epoch

    def backward(self, loss, *args, **kwargs):
        """
        To check that we don't have unwanted unused parameters.
        """
        # Call the default backward() method
        super().backward(loss, *args, **kwargs)

    def configure_optimizers(self):
        if self.balanced_mse:
            # The Balanced-MSE noise scale is optimized jointly, with its own (higher) LR
            optimizer = torch.optim.Adam([
                {'params': self.model.parameters()},
                {'params': [self.bmc.noise_sigma], 'lr': self.bmc_sigma_lr, 'name': 'noise_sigma'},
            ], lr = self.lr, weight_decay = self.l2)
        else:
            optimizer = torch.optim.Adam(self.model.parameters(), lr = self.lr, weight_decay = self.l2)
        return [optimizer], [torch.optim.lr_scheduler.StepLR(optimizer, step_size = self.step_size, gamma = self.gamma)]
