import numpy as np
"""
A CNN designed for pixel-wise analysis of Sentinel-2 satellite images.
"XceptionS2" builds on the separable convolution described by Chollet (2017) who proposed the Xception network.
Any kind of down sampling is avoided (no pooling, striding, etc.).

All details about the architecture are described in:
Lang, N., Schindler, K., Wegner, J.D.: Country-wide high-resolution vegetation height mapping with Sentinel-2,
Remote Sensing of Environment, vol. 233 (2019) <https://arxiv.org/abs/1904.13270>
"""

import torch
import torch.nn as nn
import pytorch_lightning as pl


def conv3x3(in_channels, out_channels, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=True, dilation=dilation)


def conv1x1(in_channels, out_channels, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=stride, bias=True)

class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, padding_mode='zeros'):
        super(SeparableConv2d, self).__init__()

        self.depthwise = nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=kernel_size,
                                   stride=stride, padding=padding, padding_mode=padding_mode, dilation=dilation,
                                   groups=in_channels, bias=False)

        self.pointwise = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=1, stride=1,
                                   padding=0, dilation=1, groups=1, bias=False)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class PointwiseBlock(nn.Module):

    def __init__(self, in_channels, filters, norm_layer=nn.BatchNorm2d):
        super(PointwiseBlock, self).__init__()

        self.in_channels = in_channels
        self.filters = filters

        self.conv1 = conv1x1(in_channels, filters[0])
        self.bn1 = norm_layer(filters[0])

        self.conv2 = conv1x1(filters[0], filters[1])
        self.bn2 = norm_layer(filters[1])

        self.conv3 = conv1x1(filters[1], filters[2])
        self.bn3 = norm_layer(filters[2])

        self.relu = nn.ReLU(inplace=True)
        self.conv_shortcut = conv1x1(in_channels, filters[2])
        self.bn_shortcut = norm_layer(filters[2])

    def forward(self, x):
        if self.in_channels == self.filters[-1]:
            # identity shortcut
            shortcut = x
        else:
            shortcut = self.conv_shortcut(x)
            shortcut = self.bn_shortcut(shortcut)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out = out + shortcut
        out = self.relu(out)

        return out


class SepConvBlock(nn.Module):

    def __init__(self, in_channels, filters, norm_layer=nn.BatchNorm2d, padding_mode='zeros', kernel_sizes=(3, 3)):
        super(SepConvBlock, self).__init__()

        self.in_channels = in_channels
        self.filters = filters
        # kernel_sizes: depthwise kernel of (sepconv1, sepconv2); 3 grows the receptive field by
        # 2 px, 1 adds depth without spatial reach (see XceptionS2's rf_patch)
        k1, k2 = kernel_sizes

        self.sepconv1 = SeparableConv2d(in_channels=in_channels, out_channels=filters[0], kernel_size=k1, padding=k1 // 2, padding_mode=padding_mode)
        self.bn1 = norm_layer(filters[0])

        self.sepconv2 = SeparableConv2d(in_channels=in_channels, out_channels=filters[0], kernel_size=k2, padding=k2 // 2, padding_mode=padding_mode)
        self.bn2 = norm_layer(filters[1])

        self.relu = nn.ReLU(inplace=False)
        self.conv_shortcut = conv1x1(in_channels, filters[1])
        self.bn_shortcut = norm_layer(filters[1])

    def forward(self, x):
        if self.in_channels == self.filters[-1]:
            # identity shortcut
            shortcut = x
        else:
            shortcut = self.conv_shortcut(x)
            shortcut = self.bn_shortcut(shortcut)

        out = self.relu(x)
        out = self.sepconv1(out)
        out = self.bn1(out)

        out = self.relu(out)
        out = self.sepconv2(out)
        out = self.bn2(out)

        out = out + shortcut

        return out


class ResLayer(nn.Module):
    def __init__(self, in_channels, filters):
        super(ResLayer, self).__init__()
        self.filters = filters
        self.nonlin1 = nn.ReLU(inplace=True)
        self.nonlin2 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout()
        self.w1 = nn.Conv2d(in_channels=in_channels, out_channels=filters, kernel_size=1, stride=1, bias=True)
        self.w2 = nn.Conv2d(in_channels=filters, out_channels=filters, kernel_size=1, stride=1, bias=True)

    def forward(self, x):
        y = self.w1(x)
        y = self.nonlin1(y)
        y = self.dropout1(y)
        y = self.w2(y)
        y = self.nonlin2(y)
        return x + y

def ELUplus1(x):
    elu = nn.ELU(inplace=False)(x)
    return torch.add(elu, 1.0)


def clamp_exp(x, min_x=-100, max_x=10):
    x = torch.clamp(x, min=min_x, max=max_x)
    return torch.exp(x)


class XceptionS2(nn.Module):

    def __init__(self, in_channels, out_channels=1, num_sepconv_blocks=8, num_sepconv_filters=728, returns="dense",
                long_skip=False, manual_init=False, freeze_features=False, freeze_last_mean=False, patch_size=15,
                padding_mode='zeros', rf_patch=None):

        super(XceptionS2, self).__init__()

        self.freeze_features = freeze_features
        self.freeze_last_mean = freeze_last_mean  # freeze the last linear regression layers (mean)


        self.num_sepconv_blocks = num_sepconv_blocks
        self.num_sepconv_filters = num_sepconv_filters
        self.returns = returns
        self.long_skip = long_skip

        self.entry_block = PointwiseBlock(in_channels=in_channels, filters=[128, 256, num_sepconv_filters])
        self.kernel_sizes = self.rf_kernel_sizes(num_sepconv_blocks, rf_patch)
        self.receptive_field = 1 + sum(k - 1 for ks in self.kernel_sizes for k in ks)
        self.sepconv_blocks = self._make_sepconv_blocks(padding_mode)

        self.predictions = conv1x1(in_channels=num_sepconv_filters, out_channels=out_channels)
        self.second_moments = conv1x1(in_channels=num_sepconv_filters, out_channels=out_channels)

        if self.returns == "pixel" :
            self.pixelwise = nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=patch_size, stride=1, bias=True)

        # When set, forward() also returns the penultimate feature map (used by FDS / RankSim)
        self.return_latents = False

        # initialize parameters
        if manual_init:
            print('Manual weight init with Kaiming Normal')
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.xavier_uniform_(m.weight, gain=1.0)
                    # nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu') TODO: check if kaiming would be better with ReLU (see torchvision resnet)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)  # gamma
                    nn.init.constant_(m.bias, 0)  # beta

        if self.freeze_features:
            print(
                f'Freezing feature extractor... args.freeze_features={self.freeze_features}'
            )
            # do not train the backbone of the image network
            for param in self.parameters():
                param.requires_grad = False

        # train the last layer(s) of the linear regressor
        if not self.freeze_last_mean:
            print(
                f'Unfreeze last layer (mean regressor)... args.freeze_last_mean={self.freeze_last_mean}'
            )
            for param in self.predictions.parameters():
                param.requires_grad = True

    @staticmethod
    def rf_kernel_sizes(num_blocks, rf_patch=None):
        """Depthwise kernel size (3 or 1) of each block's two separable convs.

        Default (rf_patch None): all 3x3, receptive field = 4 * num_blocks + 1.
        With rf_patch = P (odd): exactly (P - 1) / 2 of the 2 * num_blocks convs are 3x3, spread
        evenly through the depth, the rest 1x1 -> receptive field = P, so the centre pixel of a
        P x P training patch depends only on real input pixels, never on padding, while the
        network keeps its full depth. If P exceeds the all-3x3 field, every conv stays 3x3.
        """
        n = 2 * num_blocks
        if rf_patch is None:
            return [(3, 3)] * num_blocks
        assert rf_patch % 2 == 1 and rf_patch >= 1, f"rf_patch must be odd, got {rf_patch}"
        n3 = min((rf_patch - 1) // 2, n)
        k = [1] * n
        for i in (np.round(np.linspace(0, n - 1, n3)).astype(int) if n3 > 0 else []):
            k[i] = 3
        assert sum(x == 3 for x in k) == n3
        return [tuple(k[2 * b : 2 * b + 2]) for b in range(num_blocks)]

    def _make_sepconv_blocks(self, padding_mode='zeros'):
        blocks = [
            SepConvBlock(
                in_channels=self.num_sepconv_filters,
                filters=[self.num_sepconv_filters, self.num_sepconv_filters],
                padding_mode=padding_mode,
                kernel_sizes=ks,
            )
            for ks in self.kernel_sizes
        ]
        return nn.Sequential(*blocks)

    def apply_head(self, x):
        """Apply the (1x1 conv) regression head to a feature map/vector. Used by FDS to
        re-predict from calibrated center-pixel features."""
        return self.predictions(x)

    def forward(self, x):
        """
        Args:
            x: input tensor: coordinate encoding channels followed by the AEF embedding channels
        """

        # Forward pass
        x = self.entry_block(x)
        if self.long_skip:
            shortcut = x
        x = self.sepconv_blocks(x)
        if self.long_skip:
            x = x + shortcut
        predictions = self.predictions(x)

        # Return the output
        if self.returns == "dense":
            return predictions if not self.return_latents else (predictions, x)
        elif self.returns == "pixel": return self.pixelwise(predictions)
        else: raise ValueError(f"XceptionS2 model output is undefined for: returns='{self.returns}'")


# NicoNet model #######################################################################################################

class NicoNet(pl.LightningModule) :

    def __init__(self, in_features, num_outputs, num_sepconv_blocks = 8, num_sepconv_filters = 728, long_skip = False, returns = "dense", patch_size = 15,
                padding_mode = 'zeros', rf_patch = None):
        """
        This function implements the NicoNet architecture.

        Args:
        - in_features (int): number of input features
        - num_outputs (int): number of output features
        - num_sepconv_blocks (int): number of separable convolution blocks
        - num_sepconv_filters (int): number of filters in the separable convolution blocks
        - long_skip (bool): whether to use long skip connections
        - returns (str): type of output (either "dense" or "pixel")
        - padding_mode (str): padding used by the 3x3 depthwise convs ('zeros', 'reflect', 'replicate')
        - rf_patch (int or None): if set, make the receptive field exactly this many pixels (odd) by
          turning some depthwise convs into 1x1 (see XceptionS2.rf_kernel_sizes)

        Returns:
        - None
        """

        super().__init__()

        self.in_features = in_features

        self.intermediary_outputs = num_outputs

        self.body = XceptionS2(in_channels = self.in_features, out_channels = self.intermediary_outputs,
                                num_sepconv_blocks = num_sepconv_blocks, num_sepconv_filters = num_sepconv_filters,
                                returns = returns, long_skip = long_skip, manual_init = False, freeze_features = False,
                                freeze_last_mean = False, patch_size = patch_size, padding_mode = padding_mode,
                                rf_patch = rf_patch)
        if rf_patch is not None:
            print(f"NicoNet: receptive field {self.body.receptive_field} px for {patch_size} px patches; "
                  f"depthwise kernels per block {self.body.kernel_sizes}")

    def enable_latents(self, flag = True) :
        """Make the body return the penultimate feature map alongside predictions (used by FDS / RankSim)."""
        self.body.return_latents = flag

    def apply_head(self, x) :
        """Apply the regression head to a (calibrated) feature map/vector. Used by FDS."""
        return self.body.apply_head(x)

    def forward(self, x) :
        x = self.body(x) # (batch_size, intermediary_outputs, size, size)
        return x
