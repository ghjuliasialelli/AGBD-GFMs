""" 

Content: definition of the various loss-related modules and functions used throughout the torch_code/ directory.

Includes:
- `ME()` : (weighted) Mean Error;
- `RMSE()` : (weighted) Root Mean Squared Error;
- `MSE()` : (weighted) Mean Squared Error;
- `CE()` : (weighted) Entropy loss;
- `MAE()` : (weighted) Mean Absolute Error;
- `QuantileLoss()` : (weighted) pinball loss over several quantile levels;
- `MeanQuantileLoss()` : mean head (weighted) + quantile heads (unweighted pinball);
- `TrainLoss` : Module for the training loss.

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import pickle
from os.path import join
import numpy as np
from torchmetrics.classification import MulticlassF1Score

class QualityLoss(nn.Module):
    """
        Loss for mixing dense labels and sparse labels.
    """

    def __init__(self, mode, cutoff = 0.5, loss = 'MSE', version = 1):
        super(QualityLoss, self).__init__()

        assert mode in ['linear', 'log', 'exp', 'inv_log', 'random', 'false'], f"Invalid mode for QualityLoss: {mode}"
        assert cutoff in [0.10, 0.25, 0.5], f"Invalid cutoff for QualityLoss: {cutoff}"

        self.mode = mode
        self.cutoff = cutoff
        self.version = version

        # Set the reduction strategy for the loss functions
        if mode in ['random', 'false'] : reduction = 'mean'
        else: reduction = 'none'

        # Set the loss function
        if loss == 'MSE' : self.loss_fn = nn.MSELoss(reduction = reduction)
        elif loss == 'Huber' : self.loss_fn = nn.HuberLoss(reduction = reduction)
        else: raise ValueError(f"Invalid loss function: {loss}")
    
    def __call__(self, epoch, predictions, dense_labels, sparse_labels, center_x, center_y):
        """
        Args:
        - predictions: torch.Tensor, shape (batch_size, patch_size, patch_size)
        - dense_labels: torch.Tensor, shape (batch_size, patch_size, patch_size)
        - sparse_labels: torch.Tensor, shape (batch_size)
        - center_x: int, x-coordinate of the center pixel
        - center_y: int, y-coordinate of the center pixel
        """
        # predictions, shape (batch_size, patch_size, patch_size)
        # dense_labels, shape (batch_size, patch_size, patch_size)
        # sparse_labels, shape (batch_size)
        # mode: linear, log, or exp
        
        # Get the "central" pixel of the dense labels
        central_dense_labels = dense_labels[:, center_x, center_y]
        if torch.isnan(central_dense_labels).any():
            raise ValueError(f"NaN value in central_dense_labels")

        # Get the "central" pixel of the predictions
        central_predictions = predictions[:, center_x, center_y]
        if torch.isnan(central_predictions).any():
            raise ValueError(f"NaN value in central_predictions")

        # Calculate the per-sample difference between the dense and sparse labels
        # add a constant for numerical stability
        diff = torch.abs(sparse_labels - central_dense_labels) / (sparse_labels + 1e-6)
        diff[diff > self.cutoff] = self.cutoff

        # Calculate the scaling coefficient, alpha
        if self.mode == 'linear' : 
            alpha = - (1 / self.cutoff) * diff + 1
        elif self.mode == 'log' :
            cst = math.exp(1)
            alpha = torch.log((1 / self.cutoff) * diff * (1 - cst) + cst)
        elif self.mode == 'exp' :
            cst = math.log(2)
            alpha = 2 - torch.exp((1 / self.cutoff) * diff * cst)
        elif self.mode == 'inv_log' :
            cst = math.exp(-1)
            alpha = - torch.log((1 / self.cutoff) * diff * (1 - cst) + cst)
        elif self.mode == 'random' :
            alpha = 0.5
        elif self.mode == 'false' :
            alpha = 1

        # Case where alpha is a scalar
        if not torch.is_tensor(alpha) :
            dense_loss = alpha * self.loss_fn(predictions, dense_labels)
            sparse_loss = (1 - alpha) * self.loss_fn(central_predictions, sparse_labels)
            overall_loss = dense_loss + sparse_loss

        # Case where alpha is a tensor
        else:

            # Check if alpha has any NaN values
            if torch.isnan(alpha).any(): raise ValueError(f"NaN value in alpha")

            # v1
            if self.version == 1:
                dense_loss = alpha * torch.mean(torch.pow(predictions - dense_labels, 2))
                sparse_loss = (1 - alpha) * torch.mean(torch.pow(central_predictions - sparse_labels, 2))
            
            # v2
            elif self.version == 2:
                
                # Check if there is a NaN value in the predictions or in the dense labels
                if torch.isnan(predictions).any() or torch.isnan(dense_labels).any():
                    raise ValueError(f"NaN value in predictions or dense labels")
                
                # Calculate the losses
                dense_loss = alpha * self.loss_fn(predictions, dense_labels).mean(dim = (1,2)) # (batch_size, )
                sparse_loss = (1 - alpha) * self.loss_fn(central_predictions, sparse_labels) # (batch_size, )

            else: raise ValueError(f"Invalid version for QualityLoss: {self.version}")

            overall_loss = torch.mean(dense_loss + sparse_loss)

        return overall_loss


class BalancedLoss(nn.Module):
    """
    Loss for balancing the dense and sparse labels.
    """

    def __init__(self, _lambda, filter, path_h5, max_epochs = 15, loss = 'MSE', device = 'cuda'):
        super(BalancedLoss, self).__init__()

        # Set parameters
        self._lambda = _lambda
        self.filter = filter
        self.tmax = max_epochs - 1
        self.loss_fn = nn.MSELoss() if loss == 'MSE' else nn.HuberLoss()

        # Check valid parameters
        if not isinstance(_lambda, float) : assert _lambda in ['dense_gaussian', 'sparse_gaussian'], f"Invalid lambda for BalancedLoss: {_lambda}"
        assert filter in ['pct', 'R2_bin', 'none'], f"Invalid filter for BalancedLoss: {filter}"
        
        # Load the binned average values for R2_bin
        if filter == 'R2_bin' : 
            with open(join(path_h5, 'mean_agb_binned_values.pkl'), 'rb') as f:
                self.bin_avg = pickle.load(f)
                self.bin_avg = torch.tensor(np.array(list(self.bin_avg.values()))).to(device)

    def __call__(self, epoch, predictions, dense_labels, sparse_labels, center_x, center_y):
        """
        Args:
        - epoch: int, current epoch
        - predictions: torch.Tensor, shape (batch_size, patch_size, patch_size)
        - dense_labels: torch.Tensor, shape (batch_size, patch_size, patch_size)
        - sparse_labels: torch.Tensor, shape (batch_size)
        - center_x: int, x-coordinate of the center pixel
        - center_y: int, y-coordinate of the center pixel
        """

        # Get the batch size and patch size
        bs, ps, _ = predictions.shape

        # Take care of filter ---------------------------------------------------------------------

        # Get the "central" pixels of the dense labels
        central_dense_labels = dense_labels[:, center_x, center_y]

        # Get the "central" pixel of the predictions
        central_predictions = predictions[:, center_x, center_y]

        # Calculate the sparse loss
        sparse_loss = self.loss_fn(central_predictions, sparse_labels)

        # Calculate the error factor between the central dense labels and the sparse labels
        if self.filter == 'pct' :
            factor = 1 - torch.abs(sparse_labels - central_dense_labels) / (sparse_labels + 1e-6)
            factor = torch.clip(factor, 0, 1)
        elif self.filter == 'R2_bin' :
            bin_id = torch.div(sparse_labels, 50, rounding_mode = 'floor').type(torch.int)
            bin_avg = self.bin_avg[bin_id]
            factor = 1 - torch.pow(sparse_labels - central_dense_labels, 2) / (torch.pow(sparse_labels - bin_avg, 2) + 1e-6)
            factor = torch.clip(factor, 0, 1)
        elif self.filter == 'none' :
            factor = torch.ones(bs).to(predictions.device)

        # Calculate the dense loss
        SE = torch.sum(torch.pow(predictions - dense_labels, 2), dim = (1, 2)) # (bs, )
        dense_loss = torch.div(torch.sum(factor * SE), (bs * ps * ps))

        # Take care of lambda ---------------------------------------------------------------------
        if isinstance(self._lambda, float) : # constant lambda value
            overall_loss = sparse_loss + self._lambda * dense_loss
        else: # gaussian warmup
            _lambda = math.exp(-5 * (1 - math.pow(epoch / self.tmax, 2)))
            if self._lambda == 'dense_gaussian' :
                overall_loss = (1 - _lambda) * dense_loss + _lambda * sparse_loss
            elif self._lambda == 'sparse_gaussian' :
                overall_loss = (1 - _lambda) * sparse_loss + _lambda * dense_loss
        return overall_loss

class ME(nn.Module):
    """ 
        Weighted ME.
    """

    def __init__(self):
        super(ME, self).__init__()

    def __call__(self, prediction, target, weights = 1):
        prediction = prediction[:, 0]
        return torch.mean(weights * (prediction - target))

class RMSE(nn.Module):
    """ 
        Weighted RMSE.
    """

    def __init__(self):
        super(RMSE, self).__init__()
        self.mse = torch.nn.MSELoss(reduction='none')
        
    def __call__(self, prediction, target, weights = 1):
        prediction = prediction[:, 0]
        return torch.sqrt(torch.mean(weights * self.mse(prediction,target)))

class MacroF1(nn.Module):
    """ 
    Macro F1 score for multi-class classification.
    """

    def __init__(self, num_classes):
        super(MacroF1, self).__init__()
        self.f1 = MulticlassF1Score(num_classes=num_classes, average='macro', ignore_index=-1)

    def __call__(self, prediction, target, weights = 1):
        prediction = prediction[:, 0]
        return self.f1(prediction, target)

class MSE(nn.Module):
    """ 
        Weighted MSE.
    """

    def __init__(self):
        super(MSE, self).__init__()
        self.mse = torch.nn.MSELoss(reduction='none')

    def __call__(self, prediction, target, weights = 1):
        prediction = prediction[:, 0]
        return torch.mean(weights * self.mse(prediction,target))

class Huber(nn.Module):
    """ 
        Weighted Huber loss.
    """

    def __init__(self):
        super(Huber, self).__init__()
        self.huber = torch.nn.HuberLoss(reduction='none')

    def __call__(self, prediction, target, weights = 1):
        prediction = prediction[:, 0]
        return torch.mean(weights * self.huber(prediction, target))


class CE(nn.Module):
    """ 
        Weighted Cross Entropy.
    """

    def __init__(self):
        super(CE, self).__init__()
        self.CE_loss = nn.CrossEntropyLoss(reduction='none', ignore_index=-1)

    def __call__(self, prediction, target, weights = 1):
        return torch.mean(weights * self.CE_loss(prediction, target))

class MAE(nn.Module):
    """ 
        Weighted MAE .
    """

    def __init__(self):
        super(MAE, self).__init__()
    
    def __call__(self, prediction, target, weights = 1):
        prediction = prediction[:, 0]
        return torch.mean(weights * torch.abs(prediction - target))

class GaussianNLL(nn.Module):
    """
        Gaussian negative log likelihood to fit the mean and variance to p(y|x)
        Note: We estimate the heteroscedastic variance. Hence, we include the var_i of sample i in the sum over all samples N.
        Furthermore, the constant log term is discarded.
    """

    def __init__(self, eps = 1e-6):
        super(GaussianNLL, self).__init__()
        self.eps = eps

    def __call__(self, preds, target, weights = 1):
        """
        https://pytorch.org/docs/stable/generated/torch.nn.GaussianNLLLoss.html 
        """
        prediction, log_variance = preds[:, 0], preds[:, 1]
        stable_variance = torch.exp(log_variance) + self.eps
        loss = 0.5 * (torch.log(stable_variance) + torch.pow(prediction - target, 2) / stable_variance)
        return torch.mean(weights * loss)


class BalancedMSE(nn.Module):
    """
        Balanced MSE, BMC (Batch-based Monte-Carlo) variant (Ren et al., CVPR 2022).

        A closed-form reweighted MSE that corrects for the training label distribution.
        Within a batch, each prediction is scored against every batch target as a
        softmax classification whose correct class is the sample's own target; the batch
        thus acts as a Monte-Carlo sample of the (imbalanced) label prior, which is
        divided out. `noise_sigma` is a learnable scale (optimized jointly with the model).
    """

    def __init__(self, init_noise_sigma = 1.0):
        super(BalancedMSE, self).__init__()
        self.noise_sigma = nn.Parameter(torch.tensor(float(init_noise_sigma)))

    def forward(self, pred, target, weights = 1):
        pred = pred.view(-1, 1)                                          # (B, 1)
        target = target.view(-1, 1)                                     # (B, 1)
        noise_var = self.noise_sigma ** 2
        logits = -0.5 * (pred - target.t()).pow(2) / noise_var          # (B, B)
        labels = torch.arange(pred.shape[0], device=pred.device)
        loss = F.cross_entropy(logits, labels)
        loss = loss * (2 * noise_var).detach()                          # restore the MSE gradient scale
        return loss


class HLGaussian(nn.Module):
    """
        Histogram Loss with Gaussian targets (Imani & White, 2018), a.k.a. HL-Gaussian.

        The single regression output is replaced by `n_bins` output logits over a fixed
        value range. The continuous target y is turned into a soft (Gaussian) distribution
        over the bin centers, and the model is trained with cross-entropy against it. At
        inference the point estimate is the expected value of the predicted histogram,
        which also yields a free predictive distribution (uncertainty).
    """

    def __init__(self, n_bins = 100, vmin = 0.0, vmax = 500.0, sigma_factor = 2.0, eps = 1e-12):
        super(HLGaussian, self).__init__()
        edges = torch.linspace(vmin, vmax, n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer('centers', centers)            # (n_bins,)
        self.bin_width = (vmax - vmin) / n_bins
        self.sigma = sigma_factor * self.bin_width          # std of the Gaussian soft target
        self.vmin, self.vmax, self.eps = vmin, vmax, eps

    def soft_targets(self, target):
        """ Build the (B, n_bins) Gaussian soft-label distribution for each target value. """
        t = target.clamp(self.vmin, self.vmax).unsqueeze(1)                      # (B, 1)
        q = torch.exp(-0.5 * ((t - self.centers.unsqueeze(0)) / self.sigma) ** 2) # (B, n_bins)
        return q / (q.sum(dim = 1, keepdim = True) + self.eps)

    def expectation(self, preds):
        """ Point estimate = expected value of the predicted histogram. preds: (B, n_bins) logits. """
        p = torch.softmax(preds, dim = 1)
        return (p * self.centers.unsqueeze(0)).sum(dim = 1)                       # (B,)

    def forward(self, preds, target, weights = 1):
        """ preds: (B, n_bins) logits ; target: (B,) continuous AGB. """
        logp = torch.log_softmax(preds, dim = 1)
        q = self.soft_targets(target)
        ce = -(q * logp).sum(dim = 1)                                            # (B,)
        return torch.mean(weights * ce)


class QuantileLoss(nn.Module):
    """
        Quantile regression with the pinball (check) loss (Koenker & Bassett, 1978).

        One channel per quantile level tau_k. For residual u = y - q_k the loss is
        max(tau_k * u, (tau_k - 1) * u), summed over the K levels. With `sort = True` the K
        outputs are sorted before the loss (monotone rearrangement, Chernozhukov et al. 2010),
        so the predicted quantiles can never cross; the same sort must be applied wherever
        the raw outputs are read (use `self.rearrange`).
    """

    def __init__(self, quantiles = (0.1, 0.5, 0.9), sort = True):
        super(QuantileLoss, self).__init__()
        taus = torch.tensor([float(q) for q in quantiles])
        assert taus.ndim == 1 and len(taus) >= 1, "Need at least one quantile level."
        assert torch.all((taus > 0) & (taus < 1)), f"Quantile levels must lie in (0, 1), got {quantiles}."
        assert torch.all(taus[1:] > taus[:-1]), f"Quantile levels must be strictly increasing, got {quantiles}."
        self.register_buffer('taus', taus)                                        # (K,)
        self.sort = sort

    def rearrange(self, preds):
        """ preds: (B, K, ...) raw outputs -> (B, K, ...) quantiles, non-crossing if sort. """
        return torch.sort(preds, dim = 1).values if self.sort else preds

    def forward(self, preds, target, weights = 1):
        """ preds: (B, K) raw outputs ; target: (B,) continuous AGB. """
        q = self.rearrange(preds)
        u = target.unsqueeze(1) - q                                               # (B, K)
        taus = self.taus.unsqueeze(0)                                             # (1, K)
        pinball = torch.maximum(taus * u, (taus - 1) * u).sum(dim = 1)            # (B,)
        return torch.mean(weights * pinball)


class MeanQuantileLoss(nn.Module):
    """
        Mean head + quantile heads. Channel 0 is the point estimate, trained with the usual
        regression loss (`mean_loss`, e.g. MSE) and the per-sample weights (e.g. LDS), so RMSE
        and checkpoint selection stay comparable with a plain regression run. Channels 1..K are
        the quantiles, trained with the pinball loss and NO per-sample weights: reweighting
        samples by label would shift every quantile towards the upweighted labels, so a "0.9"
        output would no longer be the conditional 90th percentile.

        loss = mean_loss + qr_weight * pinball. The last two terms are kept in `self.last`
        (still attached to the graph, so their gradients can be measured separately).
    """

    def __init__(self, mean_loss, quantiles = (0.1, 0.5, 0.9), sort = True, qr_weight = 1.0):
        super(MeanQuantileLoss, self).__init__()
        self.mean_loss = mean_loss
        self.qr = QuantileLoss(quantiles = quantiles, sort = sort)
        self.qr_weight = qr_weight
        self.last = None

    def forward(self, preds, target, weights = 1):
        """ preds: (B, 1 + K) raw outputs ; target: (B,) continuous AGB. """
        mean_term = self.mean_loss(preds[:, :1], target, weights)
        qr_term = self.qr(preds[:, 1:], target)                                   # unweighted on purpose
        self.last = (mean_term, qr_term)
        return mean_term + self.qr_weight * qr_term


class MultiTaskLoss(nn.Module):
    """
        AGBD head + K auxiliary regression heads (e.g. GEDI RH98, BIOMASS forest height).
        Channel 0 is AGBD, trained with the usual loss (`main_loss`) and the per-sample weights
        (e.g. LDS), so RMSE and checkpoint selection stay comparable with a plain run.
        Channel k (1..K) is auxiliary target k, given *normalised* (mean/std) by the dataset and
        trained with an unweighted MSE that ignores NaN labels (a target missing for a sample,
        e.g. BIOMASS FH outside the frame, contributes nothing).

        loss = main_loss + sum_k aux_weights[k] * mse_k. The terms are kept in `self.last`.
    """

    def __init__(self, main_loss, aux_weights):
        super(MultiTaskLoss, self).__init__()
        self.main_loss = main_loss
        self.aux_weights = [float(w) for w in aux_weights]
        self.last = None

    def forward(self, preds, target, weights = 1):
        """ preds: (B, 1 + K) raw outputs ; target: (B, 1 + K), AGBD then the normalised aux targets. """
        assert preds.shape[1] == target.shape[1] == 1 + len(self.aux_weights), \
            f'MultiTaskLoss: preds {tuple(preds.shape)} / target {tuple(target.shape)} vs {len(self.aux_weights)} aux heads'
        main_term = self.main_loss(preds[:, :1], target[:, 0], weights)
        aux_terms = []
        for k in range(len(self.aux_weights)):
            y, p = target[:, 1 + k], preds[:, 1 + k]
            ok = torch.isfinite(y)
            # sum / max(n, 1): an all-missing batch gives 0 (with a graph), not NaN
            aux_terms.append(((p[ok] - y[ok]) ** 2).sum() / ok.sum().clamp(min = 1))
        self.last = (main_term, aux_terms)
        return main_term + sum(w * t for w, t in zip(self.aux_weights, aux_terms))


class TrainLoss(nn.Module):
    """
        Wrapper for the model's training loss.
    """

    def __init__(self, num_outputs, loss_fn, target):

        super(TrainLoss, self).__init__()
        self.task_num = num_outputs
        self.target = target

        if self.target == 'biome' :
            self.loss_fn = CE()
        
        else:
            if loss_fn == 'MSE' :
                self.loss_fn = MSE()
            elif loss_fn == 'GNLL' :
                self.loss_fn = GaussianNLL()
            elif loss_fn == 'Huber' :
                self.loss_fn = Huber()
            else: raise ValueError(f"Invalid loss function: {loss_fn}")

    def forward(self, preds, labels, weights = 1):

        return self.loss_fn(preds, labels, weights)


class JSD(nn.Module):
    """
    This function calculates the Jensen-Shannon Divergence between two probability distributions.
    """

    def __init__(self):
        super(JSD, self).__init__()
        self.kl = nn.KLDivLoss(reduction='batchmean', log_target=True)
        self.softmax = nn.Softmax(dim = 1)
        self.eps = 1e-8

    def forward(self, preds, target):
        """
        Apply the Jensen-Shannon Divergence between two probability distributions.

        Args:
        - preds: torch.Tensor, shape (batch_size, patch_size, patch_size)
        - target: torch.Tensor, shape (batch_size, patch_size, patch_size)

        Returns:
        - jsd: float, Jensen-Shannon Divergence between the two distributions.
        """

        # Apply a Softmax over each patch to get a probability distribution
        ch_dist = self.softmax(target.flatten(start_dim=1)) + self.eps
        agb_dist = self.softmax(preds.flatten(start_dim=1)) + self.eps
        
        # Apply the JSDivergence
        m = (0.5 * (ch_dist + agb_dist)).log()
        return 0.5 * (self.kl(m, ch_dist.log()) + self.kl(m, agb_dist.log()))