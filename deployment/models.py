from nico_net import NicoNet
from nico_net_gaussian import NicoNet_gaussian

from biomes import REF_BIOMES
import torch
import torch.nn as nn

###################################################################################################
# Wrapper #########################################################################################
###################################################################################################

def long_skip_applied(cfg, arch):
    """
    Whether a trained run actually used the long skip, from its saved config (dict or args).

    Until 2026-10-19 NicoNet hard-coded long_skip = False, so every 'nico' run trained before then
    has long_skip = True in its config but was trained WITHOUT the skip. The skip has no weights,
    so such a checkpoint still loads strictly into a model built with it -- and silently predicts
    something else. Runs trained since then record 'long_skip_applied'; older runs fall back to
    False for 'nico', and to their logged long_skip for 'nico_gaussian', which always honoured it.
    nico_film (Biomes runs) always honoured the flag. Use this, never cfg['long_skip'], whenever a
    trained model is rebuilt.
    """
    get = cfg.get if isinstance(cfg, dict) else (lambda k, d = None: getattr(cfg, k, d))
    applied = get('long_skip_applied', None)
    if applied is not None: return bool(applied)
    # Only GlobalMap's 'nico' ignored the flag; nico_gaussian and nico_film (Biomes) always honoured it.
    return False if arch == 'nico' else bool(get('long_skip', False))


class Net(nn.Module):
    """
    This class is a wrapper around the different models.

    Inputs are the coordinate encoding channels plus the AEF embedding channels; the only
    supported architectures are `nico` (deterministic) and `nico_gaussian` (Bayesian).
    """
    def __init__(self, model_name, emb_dim = 0, in_features = 4, num_outputs = 1, patch_size = [15, 15],
                 device = 'cpu', num_sepconv_blocks = 8, num_sepconv_filters = 728, long_skip = False,
                 padding_mode = 'zeros', returns = "dense", predict = 'agbd', rf_matches_patch = False, **kwargs):
        super(Net, self).__init__()

        # A non-default padding_mode must never be silently ignored: only the architectures
        # below thread it down to their 3x3 convs.
        SUPPORTS_PADDING_MODE = ('nico', 'nico_gaussian')
        if padding_mode not in ('zeros', 'valid') and model_name not in SUPPORTS_PADDING_MODE:
            raise ValueError(
                f"--padding_mode='{padding_mode}' is not supported by arch '{model_name}'; "
                f"only {SUPPORTS_PADDING_MODE} thread it to their convolutions."
            )

        self.model_name = model_name
        self.num_outputs = num_outputs
        self.biomes = list(REF_BIOMES.keys())
        self.returns = returns
        self.predict = predict

        # Classification head, only used for biome prediction
        if self.predict == 'biome' : self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        else: self.pool = nn.Identity()

        if rf_matches_patch and self.model_name != "nico":
            raise ValueError(f"--rf_matches_patch is only implemented for arch 'nico', not '{model_name}'.")

        # Nico net, deterministic
        if self.model_name == "nico":
            self.model = NicoNet(in_features = in_features, num_outputs = num_outputs, num_sepconv_blocks = num_sepconv_blocks,
                                    num_sepconv_filters = num_sepconv_filters, long_skip = long_skip, returns = returns,
                                    patch_size = patch_size[0], padding_mode = padding_mode,
                                    rf_patch = patch_size[0] if rf_matches_patch else None)

        # Nico net with FiLM (Biomes' nico_film; used here for FiLM-ensemble checkpoints, whose
        # members are selected by a one-hot code passed with the input: model((x, member_onehot)))
        elif self.model_name == "nico_film":
            from nico_net_film import NicoNet_FiLM
            self.model = NicoNet_FiLM(in_features = in_features, num_outputs = num_outputs, emb_dim = emb_dim,
                                      biome_dim = kwargs.get('biome_dim', 128), num_sepconv_blocks = num_sepconv_blocks,
                                      num_sepconv_filters = num_sepconv_filters, long_skip = long_skip, returns = returns,
                                      patch_size = patch_size[0], only_entry = kwargs.get('only_entry', False),
                                      linear_emb = kwargs.get('linear_emb', False), padding_mode = padding_mode)

        # Nico net, Bayesian
        # Its backbone uses a different `returns` vocabulary than NicoNet. Use 'targets', which
        # emits ONE tensor of num_outputs channels: GaussianNLL reads the mean from channel 0 and
        # the log-variance from channel 1 (loss.py), so GNLL needs num_outputs = 2. The backbone's
        # 'variances_*' modes return a (mean, variance) TUPLE instead, which collides with the
        # (predictions, latents) tuple convention in Net.forward / wrapper.py -- do not use them.
        elif self.model_name == "nico_gaussian":
            gaussian_returns = 'targets' if returns == 'dense' else returns
            self.model = NicoNet_gaussian(in_features = in_features, num_outputs = num_outputs, num_sepconv_blocks = num_sepconv_blocks,
                                        num_sepconv_filters = num_sepconv_filters, long_skip = long_skip,
                                        returns = gaussian_returns, patch_size = patch_size[0], padding_mode = padding_mode)

        else:
            raise NotImplementedError(f"unknown model name '{model_name}'; supported: 'nico', 'nico_film', 'nico_gaussian'")

    def enable_latents(self, flag = True):
        """Make the underlying model return penultimate features (used by FDS / RankSim)."""
        if hasattr(self.model, 'enable_latents'): self.model.enable_latents(flag)
        else: raise NotImplementedError(f'enable_latents not supported for {self.model_name}')

    def apply_head(self, x):
        """Apply the regression head to a (calibrated) feature map/vector (used by FDS)."""
        if hasattr(self.model, 'apply_head'): return self.model.apply_head(x)
        else: raise NotImplementedError(f'apply_head not supported for {self.model_name}')

    def forward(self, x):
        y = self.model(x)
        latents = None
        if isinstance(y, tuple): y, latents = y
        y = self.pool(y)
        return (y, latents) if latents is not None else y
