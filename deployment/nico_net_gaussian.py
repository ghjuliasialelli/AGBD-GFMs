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

    def __init__(self, in_channels, filters, norm_layer=nn.BatchNorm2d, padding_mode='zeros'):
        super(SepConvBlock, self).__init__()

        self.in_channels = in_channels
        self.filters = filters

        self.sepconv1 = SeparableConv2d(in_channels=in_channels, out_channels=filters[0], kernel_size=3, padding_mode=padding_mode)
        self.bn1 = norm_layer(filters[0])

        self.sepconv2 = SeparableConv2d(in_channels=in_channels, out_channels=filters[0], kernel_size=3, padding_mode=padding_mode)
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

#
# class GeoPriorNet(nn.Module):
#     """
#     This is a fully convolutional version of the GeoPrior FCN proposed by Mac Aodha et al. (2019)
#     """
#
#     def __init__(self, in_channels, filters=256):
#         super(GeoPriorNet, self).__init__()
#
#         self.feats = nn.Sequential(conv1x1(in_channels=in_channels, out_channels=filters),
#                                    nn.ReLU(inplace=True),
#                                    ResLayer(in_channels=filters, filters=filters),
#                                    ResLayer(in_channels=filters, filters=filters),
#                                    ResLayer(in_channels=filters, filters=filters),
#                                    ResLayer(in_channels=filters, filters=filters))
#
#         self.geo_scale = conv1x1(in_channels=filters, out_channels=1)
#         self.geo_shift = conv1x1(in_channels=filters, out_channels=1)
#
#     def forward(self, x):
#         x = self.feats(x)
#         scale = self.geo_scale(x) + 1  # initially around 1
#         shift = self.geo_shift(x)      # initially around 0
#         return scale, shift


def ELUplus1(x):
    elu = nn.ELU(inplace=False)(x)
    return torch.add(elu, 1.0)


def clamp_exp(x, min_x=-100, max_x=10):
    x = torch.clamp(x, min=min_x, max=max_x)
    return torch.exp(x)


class XceptionS2(nn.Module):

    def __init__(self, in_channels, out_channels=1, num_sepconv_blocks=8, num_sepconv_filters=728, returns="targets",
                 var_activation='relu', min_var=0.0, detach_var_input=False, long_skip=False, manual_init=False,
                 freeze_features=False, freeze_last_mean=False, freeze_last_var=False, padding_mode='zeros'):

        super(XceptionS2, self).__init__()

        self.var_activation_dict = {'relu': nn.ReLU(inplace=False),
                                    'elu': ELUplus1,
                                    'exp': clamp_exp}

        self.freeze_features = freeze_features
        self.freeze_last_mean = freeze_last_mean  # freeze the last linear regression layers (mean)
        self.freeze_last_var = freeze_last_var  # freeze the last linear regression layers (var)


        self.num_sepconv_blocks = num_sepconv_blocks
        self.num_sepconv_filters = num_sepconv_filters
        self.returns = returns
        self.min_var = min_var
        self.detach_var_input = detach_var_input
        self.long_skip = long_skip

        self.entry_block = PointwiseBlock(in_channels=in_channels, filters=[128, 256, num_sepconv_filters])
        self.sepconv_blocks = self._make_sepconv_blocks(padding_mode)

        self.predictions = conv1x1(in_channels=num_sepconv_filters, out_channels=out_channels)
        self.variances = conv1x1(in_channels=num_sepconv_filters, out_channels=out_channels)
        self.second_moments = conv1x1(in_channels=num_sepconv_filters, out_channels=out_channels)

        self.var_activation = self.var_activation_dict[var_activation]

        # When set, forward() also returns the penultimate feature map (used by FDS / RankSim)
        self.return_latents = False

        # branch that learns to scale and shift based on geographical coordinate
        # if self.geo_shift or self.geo_scale:
        #     print('Init GeoPriorNet...')
        #     self.geo_prior_net = GeoPriorNet(in_channels=3, filters=256)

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
            # train geo_prior_net
            # if self.geo_shift or self.geo_scale:
            #     for param in self.geo_prior_net.parameters():
            #         param.requires_grad = True

        # train the last layer(s) of the linear regressor
        if not self.freeze_last_mean:
            print(
                f'Unfreeze last layer (mean regressor)... args.freeze_last_mean={self.freeze_last_mean}'
            )
            for param in self.predictions.parameters():
                param.requires_grad = True
        if not self.freeze_last_var:
            print(
                f'Unfreeze last layer (var regressor)... args.freeze_last_mean={self.freeze_last_var}'
            )
            for param in self.variances.parameters():
                param.requires_grad = True

    def _make_sepconv_blocks(self, padding_mode='zeros'):
        blocks = [
            SepConvBlock(
                in_channels=self.num_sepconv_filters,
                filters=[self.num_sepconv_filters, self.num_sepconv_filters],
                padding_mode=padding_mode,
            )
            for _ in range(self.num_sepconv_blocks)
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
        # if self.geo_shift or self.geo_scale:
        #     # extract lat lon layers from input (last three channels)
        #     lat_lon_inputs = x[:, 12:15, :, :]
        #     # compute geo_shift, geo_scale
        #     geo_scale, geo_shift = self.geo_prior_net(lat_lon_inputs)

        # if self.separate_lat_lon:
        #     # pass only sentinel-2 bands to the xception backbone
        #     x = x[:, :12, :, :]

        x = self.entry_block(x)
        if self.long_skip:
            shortcut = x
        x = self.sepconv_blocks(x)
        if self.long_skip:
            x = x + shortcut
        predictions = self.predictions(x)

        # if self.geo_shift and self.geo_scale:
        #     predictions = predictions * geo_scale + geo_shift
        # elif self.geo_shift:
        #     predictions = predictions + geo_shift

        if self.returns == "targets":
            return predictions if not self.return_latents else (predictions, x)

        elif self.returns in ["variances_exp", "variances_exp_geo_shift_scale"]:
            if self.return_latents:
                # These modes already return a (mean, variance) tuple, which cannot be told
                # apart from the (predictions, latents) tuple that Net.forward unpacks.
                raise ValueError(
                    f"return_latents is not supported with returns='{self.returns}'; "
                    f"use returns='targets' (num_outputs=2 carries mean + log-variance)."
                )
            log_variances = self.variances(x)

            # if self.geo_scale:
            #     # equivalent to: log(var) = log(var_normalized * geo_scale**2) = log(var_normalized) + log(geo_scale**2)
            #     log_variances = log_variances + torch.log(geo_scale**2)

            variances = clamp_exp(log_variances)

            # if self.returns == 'variances_exp_geo_shift_scale':
            #     return predictions, variances, geo_shift, geo_scale
            # else:
            #     return predictions, variances
            return predictions, variances

        elif self.returns == "variances":
            if self.detach_var_input:
                x = x.detach()
            variances_tmp = self.variances(x)
            variances = self._constrain_variances(variances_tmp)
            return predictions, variances

        elif self.returns == "var_from_second_moments":
            if self.detach_var_input:
                x = x.detach()
            second_moments = self.second_moments(x)
            variances_tmp = second_moments - predictions**2
            variances = self._constrain_variances(variances_tmp)
            return predictions, variances, second_moments

        else:
            raise ValueError(
                f"XceptionS2 model output is undefined for: returns='{self.returns}'"
            )

    def _constrain_variances(self, variances_tmp):
        variances_tmp = self.var_activation(variances_tmp)
        return variances_tmp + self.min_var


# Multi Task Xception ###################################################################################################

class NicoNet_gaussian(pl.LightningModule) :
    """
        Module defining the Multi Task (MT) version of the Xception architecture. It is made of:
    """

    def __init__(self, in_features, num_outputs, num_sepconv_blocks = 8, num_sepconv_filters = 728,
                long_skip = False, returns = 'variances_exp', patch_size = 15, padding_mode = 'zeros'):
        """
            - `in_features` (int) : `in_channels` expected by the first layer;
            - `num_outputs` (int) : `out_channels` expected by the last layer of the body;
            - `padding_mode` (str) : padding used by the 3x3 depthwise convs ('zeros', 'reflect', 'replicate')
            - `returns` (str) : this backbone's own vocabulary -- 'targets' for a point estimate,
              or 'variances_exp' / 'variances' / 'var_from_second_moments' to also return the
              predictive variance (what GNLL needs). NOTE this is NOT the 'dense'/'pixel'
              vocabulary used by NicoNet; models.py translates.
        """

        super().__init__()

        self.in_features = in_features

        self.intermediary_outputs = num_outputs


        self.body = XceptionS2(in_channels=self.in_features, out_channels=self.intermediary_outputs,
                 num_sepconv_blocks=num_sepconv_blocks, num_sepconv_filters=num_sepconv_filters, returns=returns,
                 var_activation='relu', min_var=0.0, detach_var_input=False, long_skip=long_skip, manual_init=False,
                 freeze_features=False, freeze_last_mean=False, freeze_last_var=False, padding_mode=padding_mode)


    def enable_latents(self, flag = True) :
        """Make the body return the penultimate feature map alongside predictions (used by FDS / RankSim)."""
        self.body.return_latents = flag

    def apply_head(self, x) :
        """Apply the regression head to a (calibrated) feature map/vector. Used by FDS."""
        return self.body.apply_head(x)

    def forward(self, x) :
        x = self.body(x) # (batch_size, intermediary_outputs, size, size)
        return x
