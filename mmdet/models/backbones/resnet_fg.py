# Copyright (c) OpenMMLab. All rights reserved.
import warnings

import math
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
import torch.nn.functional as F

from mmcv.cnn import build_conv_layer, build_norm_layer, build_plugin_layer
from mmengine.model import BaseModule
from networkx.classes.filters import hide_edges
from torch.nn.modules.batchnorm import _BatchNorm
from transformers import AutoImageProcessor, AutoModel, Dinov2Backbone
from torchvision import transforms
import torchvision.transforms as T

from mmdet.registry import MODELS
from ..layers import ResLayer


class FeatureIntervention(nn.Module):
    def __init__(self, mode='mul', alpha=1.0, mid_channels=None):
        """
        mode: 'mul' (F * (1 + alpha*mask)), 'concat' (concat mask channel then conv),
              'attn' (mask produces spatial attention map via small conv)
        alpha: initial scaling for 'mul' mode (can be float or nn.Parameter if trainable)
        mid_channels: required for 'concat' to reduce channels after concat
        """
        super().__init__()
        assert mode in ('mul', 'concat', 'attn')
        self.mode = mode
        if isinstance(alpha, float):
            self.alpha = nn.Parameter(torch.tensor(alpha), requires_grad=True)  # learnable scalar
        else:
            self.alpha = alpha
        if mode == 'concat':
            assert mid_channels is not None, "mid_channels needed for concat mode"
            # 1 extra channel concatenated
            self.reduce = nn.Conv2d(mid_channels + 1, mid_channels, kernel_size=1, bias=False)
            self.bn = nn.BatchNorm2d(mid_channels)
            self.act = nn.ReLU(inplace=True)
        if mode == 'attn':
            # small conv to produce attention map from mask (after upsample)
            self.attn_conv = nn.Sequential(
                nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False),
                nn.Sigmoid()
            )

    def forward(self, feats, mask_logits):
        """
        feats: list of feature maps [F1..Fk] (B,Ci,Hi,Wi)
        mask_logits: logits of mask (B,1,H_mask,W_mask)  (no sigmoid)
        return: list of modified features (same shapes as feats)
        """
        # We'll use sigmoid(mask_logits) as spatial map in [0,1]
        mask_prob = torch.sigmoid(mask_logits)

        out_feats = []
        for f in feats:
            _, C, H, W = f.shape
            # upsample mask to feature resolution
            m = F.interpolate(mask_prob, size=(H, W), mode='bilinear', align_corners=False)
            if self.mode == 'mul':
                # broadcast multiply: F' = F * (1 + alpha * m)
                # ensure alpha is scalar
                scale = 1.0 + self.alpha * m  # shape [B,1,H,W], broadcasts to channels
                f_mod = f * scale
            elif self.mode == 'concat':
                # concat along channel: [B, C+1, H, W]
                f_cat = torch.cat([f, m], dim=1)
                # assume mid_channels matches C
                f_mod = self.act(self.bn(self.reduce(f_cat)))
            elif self.mode == 'attn':
                attn = self.attn_conv(m)  # [B,1,H,W] in (0,1)
                f_mod = f * attn
            else:
                raise NotImplementedError
            out_feats.append(f_mod)
        return out_feats

class FG_Net(nn.Module):
    def __init__(self, in_channels_list, mid_channels=128):
        super(FG_Net, self).__init__()
        # 对每层特征进行通道压缩
        self.reduce_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, mid_channels, kernel_size=1),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU(inplace=True)
            ) for in_ch in in_channels_list
        ])

        # 特征融合卷积
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(mid_channels * len(in_channels_list), mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
        )

        # 前景掩码预测层
        self.pred_head = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels // 2, 1, kernel_size=1)
        )

    def forward(self, features):
        """
        features: List of multi-scale feature maps from backbone, e.g. [C2, C3, C4, C5]
        """
        # 先将所有特征调整到相同空间分辨率（通常是最高分辨率层）
        target_size = features[0].shape[2:]
        resized_feats = []

        for i, feat in enumerate(features):
            feat = self.reduce_convs[i](feat)
            if feat.shape[2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            resized_feats.append(feat)

        # 拼接并融合
        fused_feat = torch.cat(resized_feats, dim=1)
        fused_feat = self.fuse_conv(fused_feat)

        # 输出前景掩码概率图
        pred_mask = self.pred_head(fused_feat)
        # pred_mask = torch.sigmoid(pred_mask)  # 输出为 [B, 1, H, W]

        return pred_mask


class BasicBlock(BaseModule):
    expansion = 1

    def __init__(self,
                 inplanes,
                 planes,
                 stride=1,
                 dilation=1,
                 downsample=None,
                 style='pytorch',
                 with_cp=False,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 dcn=None,
                 plugins=None,
                 init_cfg=None):
        super(BasicBlock, self).__init__(init_cfg)
        assert dcn is None, 'Not implemented yet.'
        assert plugins is None, 'Not implemented yet.'

        self.norm1_name, norm1 = build_norm_layer(norm_cfg, planes, postfix=1)
        self.norm2_name, norm2 = build_norm_layer(norm_cfg, planes, postfix=2)

        self.conv1 = build_conv_layer(
            conv_cfg,
            inplanes,
            planes,
            3,
            stride=stride,
            padding=dilation,
            dilation=dilation,
            bias=False)
        self.add_module(self.norm1_name, norm1)
        self.conv2 = build_conv_layer(
            conv_cfg, planes, planes, 3, padding=1, bias=False)
        self.add_module(self.norm2_name, norm2)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation
        self.with_cp = with_cp

    @property
    def norm1(self):
        """nn.Module: normalization layer after the first convolution layer"""
        return getattr(self, self.norm1_name)

    @property
    def norm2(self):
        """nn.Module: normalization layer after the second convolution layer"""
        return getattr(self, self.norm2_name)

    def forward(self, x):
        """Forward function."""

        def _inner_forward(x):
            identity = x

            out = self.conv1(x)
            out = self.norm1(out)
            out = self.relu(out)

            out = self.conv2(out)
            out = self.norm2(out)

            if self.downsample is not None:
                identity = self.downsample(x)

            out += identity

            return out

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(_inner_forward, x)
        else:
            out = _inner_forward(x)

        out = self.relu(out)

        return out


class Bottleneck(BaseModule):
    expansion = 4

    def __init__(self,
                 inplanes,
                 planes,
                 stride=1,
                 dilation=1,
                 downsample=None,
                 style='pytorch',
                 with_cp=False,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 dcn=None,
                 plugins=None,
                 init_cfg=None):
        """Bottleneck block for ResNet.

        If style is "pytorch", the stride-two layer is the 3x3 conv layer, if
        it is "caffe", the stride-two layer is the first 1x1 conv layer.
        """
        super(Bottleneck, self).__init__(init_cfg)
        assert style in ['pytorch', 'caffe']
        assert dcn is None or isinstance(dcn, dict)
        assert plugins is None or isinstance(plugins, list)
        if plugins is not None:
            allowed_position = ['after_conv1', 'after_conv2', 'after_conv3']
            assert all(p['position'] in allowed_position for p in plugins)

        self.inplanes = inplanes
        self.planes = planes
        self.stride = stride
        self.dilation = dilation
        self.style = style
        self.with_cp = with_cp
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.dcn = dcn
        self.with_dcn = dcn is not None
        self.plugins = plugins
        self.with_plugins = plugins is not None

        if self.with_plugins:
            # collect plugins for conv1/conv2/conv3
            self.after_conv1_plugins = [
                plugin['cfg'] for plugin in plugins
                if plugin['position'] == 'after_conv1'
            ]
            self.after_conv2_plugins = [
                plugin['cfg'] for plugin in plugins
                if plugin['position'] == 'after_conv2'
            ]
            self.after_conv3_plugins = [
                plugin['cfg'] for plugin in plugins
                if plugin['position'] == 'after_conv3'
            ]

        if self.style == 'pytorch':
            self.conv1_stride = 1
            self.conv2_stride = stride
        else:
            self.conv1_stride = stride
            self.conv2_stride = 1

        self.norm1_name, norm1 = build_norm_layer(norm_cfg, planes, postfix=1)
        self.norm2_name, norm2 = build_norm_layer(norm_cfg, planes, postfix=2)
        self.norm3_name, norm3 = build_norm_layer(
            norm_cfg, planes * self.expansion, postfix=3)

        self.conv1 = build_conv_layer(
            conv_cfg,
            inplanes,
            planes,
            kernel_size=1,
            stride=self.conv1_stride,
            bias=False)
        self.add_module(self.norm1_name, norm1)
        fallback_on_stride = False
        if self.with_dcn:
            fallback_on_stride = dcn.pop('fallback_on_stride', False)
        if not self.with_dcn or fallback_on_stride:
            self.conv2 = build_conv_layer(
                conv_cfg,
                planes,
                planes,
                kernel_size=3,
                stride=self.conv2_stride,
                padding=dilation,
                dilation=dilation,
                bias=False)
        else:
            assert self.conv_cfg is None, 'conv_cfg must be None for DCN'
            self.conv2 = build_conv_layer(
                dcn,
                planes,
                planes,
                kernel_size=3,
                stride=self.conv2_stride,
                padding=dilation,
                dilation=dilation,
                bias=False)

        self.add_module(self.norm2_name, norm2)
        self.conv3 = build_conv_layer(
            conv_cfg,
            planes,
            planes * self.expansion,
            kernel_size=1,
            bias=False)
        self.add_module(self.norm3_name, norm3)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

        if self.with_plugins:
            self.after_conv1_plugin_names = self.make_block_plugins(
                planes, self.after_conv1_plugins)
            self.after_conv2_plugin_names = self.make_block_plugins(
                planes, self.after_conv2_plugins)
            self.after_conv3_plugin_names = self.make_block_plugins(
                planes * self.expansion, self.after_conv3_plugins)

    def make_block_plugins(self, in_channels, plugins):
        """make plugins for block.

        Args:
            in_channels (int): Input channels of plugin.
            plugins (list[dict]): List of plugins cfg to build.

        Returns:
            list[str]: List of the names of plugin.
        """
        assert isinstance(plugins, list)
        plugin_names = []
        for plugin in plugins:
            plugin = plugin.copy()
            name, layer = build_plugin_layer(
                plugin,
                in_channels=in_channels,
                postfix=plugin.pop('postfix', ''))
            assert not hasattr(self, name), f'duplicate plugin {name}'
            self.add_module(name, layer)
            plugin_names.append(name)
        return plugin_names

    def forward_plugin(self, x, plugin_names):
        out = x
        for name in plugin_names:
            out = getattr(self, name)(out)
        return out

    @property
    def norm1(self):
        """nn.Module: normalization layer after the first convolution layer"""
        return getattr(self, self.norm1_name)

    @property
    def norm2(self):
        """nn.Module: normalization layer after the second convolution layer"""
        return getattr(self, self.norm2_name)

    @property
    def norm3(self):
        """nn.Module: normalization layer after the third convolution layer"""
        return getattr(self, self.norm3_name)

    def forward(self, x):
        """Forward function."""

        def _inner_forward(x):
            identity = x
            out = self.conv1(x)
            out = self.norm1(out)
            out = self.relu(out)

            if self.with_plugins:
                out = self.forward_plugin(out, self.after_conv1_plugin_names)

            out = self.conv2(out)
            out = self.norm2(out)
            out = self.relu(out)

            if self.with_plugins:
                out = self.forward_plugin(out, self.after_conv2_plugin_names)

            out = self.conv3(out)
            out = self.norm3(out)

            if self.with_plugins:
                out = self.forward_plugin(out, self.after_conv3_plugin_names)

            if self.downsample is not None:
                identity = self.downsample(x)

            out += identity

            return out

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(_inner_forward, x)
        else:
            out = _inner_forward(x)

        out = self.relu(out)

        return out


@MODELS.register_module()
class ResNet_FGCA(BaseModule):
    """ResNet backbone with foreground prediction.

    Args:
        depth (int): Depth of resnet, from {18, 34, 50, 101, 152}.
        stem_channels (int | None): Number of stem channels. If not specified,
            it will be the same as `base_channels`. Default: None.
        base_channels (int): Number of base channels of res layer. Default: 64.
        in_channels (int): Number of input image channels. Default: 3.
        num_stages (int): Resnet stages. Default: 4.
        strides (Sequence[int]): Strides of the first block of each stage.
        dilations (Sequence[int]): Dilation of each stage.
        out_indices (Sequence[int]): Output from which stages.
        style (str): `pytorch` or `caffe`. If set to "pytorch", the stride-two
            layer is the 3x3 conv layer, otherwise the stride-two layer is
            the first 1x1 conv layer.
        deep_stem (bool): Replace 7x7 conv in input stem with 3 3x3 conv
        avg_down (bool): Use AvgPool instead of stride conv when
            downsampling in the bottleneck.
        frozen_stages (int): Stages to be frozen (stop grad and set eval mode).
            -1 means not freezing any parameters.
        norm_cfg (dict): Dictionary to construct and config norm layer.
        norm_eval (bool): Whether to set norm layers to eval mode, namely,
            freeze running stats (mean and var). Note: Effect on Batch Norm
            and its variants only.
        plugins (list[dict]): List of plugins for stages, each dict contains:

            - cfg (dict, required): Cfg dict to build plugin.
            - position (str, required): Position inside block to insert
              plugin, options are 'after_conv1', 'after_conv2', 'after_conv3'.
            - stages (tuple[bool], optional): Stages to apply plugin, length
              should be same as 'num_stages'.
        with_cp (bool): Use checkpoint or not. Using checkpoint will save some
            memory while slowing down the training speed.
        zero_init_residual (bool): Whether to use zero init for last norm layer
            in resblocks to let them behave as identity.
        pretrained (str, optional): model pretrained path. Default: None
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None

    Example:
        >>> from mmdet.models import ResNet
        >>> import torch
        >>> self = ResNet(depth=18)
        >>> self.eval()
        >>> inputs = torch.rand(1, 3, 32, 32)
        >>> level_outputs = self.forward(inputs)
        >>> for level_out in level_outputs:
        ...     print(tuple(level_out.shape))
        (1, 64, 8, 8)
        (1, 128, 4, 4)
        (1, 256, 2, 2)
        (1, 512, 1, 1)
    """

    arch_settings = {
        18: (BasicBlock, (2, 2, 2, 2)),
        34: (BasicBlock, (3, 4, 6, 3)),
        50: (Bottleneck, (3, 4, 6, 3)),
        101: (Bottleneck, (3, 4, 23, 3)),
        152: (Bottleneck, (3, 8, 36, 3))
    }

    def __init__(self,
                 depth,
                 in_channels=3,
                 stem_channels=None,
                 base_channels=64,
                 bce_loss_weight=1,
                 num_stages=4,
                 strides=(1, 2, 2, 2),
                 dilations=(1, 1, 1, 1),
                 out_indices=(0, 1, 2, 3),
                 style='pytorch',
                 deep_stem=False,
                 avg_down=False,
                 frozen_stages=-1,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', requires_grad=True),
                 norm_eval=True,
                 dcn=None,
                 stage_with_dcn=(False, False, False, False),
                 plugins=None,
                 with_cp=False,
                 zero_init_residual=True,
                 pretrained=None,
                 init_cfg=None):
        super(ResNet_FGCA, self).__init__(init_cfg)
        self.bce_loss_weight = bce_loss_weight
        self.zero_init_residual = zero_init_residual
        if depth not in self.arch_settings:
            raise KeyError(f'invalid depth {depth} for resnet')

        block_init_cfg = None
        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be specified at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is None:
            if init_cfg is None:
                self.init_cfg = [
                    dict(type='Kaiming', layer='Conv2d'),
                    dict(
                        type='Constant',
                        val=1,
                        layer=['_BatchNorm', 'GroupNorm'])
                ]
                block = self.arch_settings[depth][0]
                if self.zero_init_residual:
                    if block is BasicBlock:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm2'))
                    elif block is Bottleneck:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm3'))
        else:
            raise TypeError('pretrained must be a str or None')

        self.depth = depth
        if stem_channels is None:
            stem_channels = base_channels
        self.stem_channels = stem_channels
        self.base_channels = base_channels
        self.num_stages = num_stages
        assert num_stages >= 1 and num_stages <= 4
        self.strides = strides
        self.dilations = dilations
        assert len(strides) == len(dilations) == num_stages
        self.out_indices = out_indices
        assert max(out_indices) < num_stages
        self.style = style
        self.deep_stem = deep_stem
        self.avg_down = avg_down
        self.frozen_stages = frozen_stages
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.with_cp = with_cp
        self.norm_eval = norm_eval
        self.dcn = dcn
        self.stage_with_dcn = stage_with_dcn
        if dcn is not None:
            assert len(stage_with_dcn) == num_stages
        self.plugins = plugins
        self.block, stage_blocks = self.arch_settings[depth]
        self.stage_blocks = stage_blocks[:num_stages]
        self.inplanes = stem_channels

        self._make_stem_layer(in_channels, stem_channels)

        self.res_layers = []
        for i, num_blocks in enumerate(self.stage_blocks):
            stride = strides[i]
            dilation = dilations[i]
            dcn = self.dcn if self.stage_with_dcn[i] else None
            if plugins is not None:
                stage_plugins = self.make_stage_plugins(plugins, i)
            else:
                stage_plugins = None
            planes = base_channels * 2**i
            res_layer = self.make_res_layer(
                block=self.block,
                inplanes=self.inplanes,
                planes=planes,
                num_blocks=num_blocks,
                stride=stride,
                dilation=dilation,
                style=self.style,
                avg_down=self.avg_down,
                with_cp=with_cp,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                dcn=dcn,
                plugins=stage_plugins,
                init_cfg=block_init_cfg)
            self.inplanes = planes * self.block.expansion
            layer_name = f'layer{i + 1}'
            self.add_module(layer_name, res_layer)
            self.res_layers.append(layer_name)

        if self.block is BasicBlock:
            expansion = 1
        else:
            expansion = 4

        in_channels_list = [
            base_channels * 2 ** i * expansion for i in range(self.num_stages)
        ]
        self.fg_net = FG_Net(in_channels_list=in_channels_list, mid_channels=128)

        # === 前景掩码损失 ===
        self.mask_loss_fn = nn.BCEWithLogitsLoss()

        self._freeze_stages()

        self.feat_dim = self.block.expansion * base_channels * 2**(
            len(self.stage_blocks) - 1)

    def make_stage_plugins(self, plugins, stage_idx):
        """Make plugins for ResNet ``stage_idx`` th stage.

        Currently we support to insert ``context_block``,
        ``empirical_attention_block``, ``nonlocal_block`` into the backbone
        like ResNet/ResNeXt. They could be inserted after conv1/conv2/conv3 of
        Bottleneck.

        An example of plugins format could be:

        Examples:
            >>> plugins=[
            ...     dict(cfg=dict(type='xxx', arg1='xxx'),
            ...          stages=(False, True, True, True),
            ...          position='after_conv2'),
            ...     dict(cfg=dict(type='yyy'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3'),
            ...     dict(cfg=dict(type='zzz', postfix='1'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3'),
            ...     dict(cfg=dict(type='zzz', postfix='2'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3')
            ... ]
            >>> self = ResNet(depth=18)
            >>> stage_plugins = self.make_stage_plugins(plugins, 0)
            >>> assert len(stage_plugins) == 3

        Suppose ``stage_idx=0``, the structure of blocks in the stage would be:

        .. code-block:: none

            conv1-> conv2->conv3->yyy->zzz1->zzz2

        Suppose 'stage_idx=1', the structure of blocks in the stage would be:

        .. code-block:: none

            conv1-> conv2->xxx->conv3->yyy->zzz1->zzz2

        If stages is missing, the plugin would be applied to all stages.

        Args:
            plugins (list[dict]): List of plugins cfg to build. The postfix is
                required if multiple same type plugins are inserted.
            stage_idx (int): Index of stage to build

        Returns:
            list[dict]: Plugins for current stage
        """
        stage_plugins = []
        for plugin in plugins:
            plugin = plugin.copy()
            stages = plugin.pop('stages', None)
            assert stages is None or len(stages) == self.num_stages
            # whether to insert plugin into current stage
            if stages is None or stages[stage_idx]:
                stage_plugins.append(plugin)

        return stage_plugins

    def make_res_layer(self, **kwargs):
        """Pack all blocks in a stage into a ``ResLayer``."""
        return ResLayer(**kwargs)

    @property
    def norm1(self):
        """nn.Module: the normalization layer named "norm1" """
        return getattr(self, self.norm1_name)

    def _make_stem_layer(self, in_channels, stem_channels):
        if self.deep_stem:
            self.stem = nn.Sequential(
                build_conv_layer(
                    self.conv_cfg,
                    in_channels,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels)[1],
                nn.ReLU(inplace=True))
        else:
            self.conv1 = build_conv_layer(
                self.conv_cfg,
                in_channels,
                stem_channels,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False)
            self.norm1_name, norm1 = build_norm_layer(
                self.norm_cfg, stem_channels, postfix=1)
            self.add_module(self.norm1_name, norm1)
            self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            if self.deep_stem:
                self.stem.eval()
                for param in self.stem.parameters():
                    param.requires_grad = False
            else:
                self.norm1.eval()
                for m in [self.conv1, self.norm1]:
                    for param in m.parameters():
                        param.requires_grad = False

        for i in range(1, self.frozen_stages + 1):
            m = getattr(self, f'layer{i}')
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

    def forward(self, x):
        """Forward function."""
        if x.dim() == 5:
            fg_mask_gt = x[2].mean(dim=1, keepdim=True) / 255
            if self.deep_stem:
                x_f = self.stem(x[0])
                x_cf = self.stem(x[1])
            else:
                x_f = self.conv1(x[0])
                x_f = self.norm1(x_f)
                x_f = self.relu(x_f)

                x_cf = self.conv1(x[1])
                x_cf = self.norm1(x_cf)
                x_cf = self.relu(x_cf)
            x_f = self.maxpool(x_f)
            x_cf = self.maxpool(x_cf)
            outs = []
            outs_cf = []
            for i, layer_name in enumerate(self.res_layers):
                res_layer = getattr(self, layer_name)
                x_f = res_layer(x_f)
                x_cf = res_layer(x_cf)
                if i in self.out_indices:
                    outs.append(x_f)
                    outs_cf.append(x_cf)

            # === 计算前景预测结果 ===
            pred_mask = self.fg_net(outs)
            pred_mask_cf = self.fg_net(outs_cf)

        # === 训练阶段计算损失 ===
            fg_mask_gt = F.interpolate(fg_mask_gt, size=pred_mask.shape[-2:], mode='bilinear', align_corners=False)
            mask_loss = self.bce_loss_weight * (self.mask_loss_fn(pred_mask, fg_mask_gt) + self.mask_loss_fn(pred_mask_cf, fg_mask_gt))
            # causal_attention_loss = self.js_alignment_loss(pred_mask, pred_mask_cf) + 0.5 * self.l1_alignment_loss(pred_mask, pred_mask_cf)
            # causal_attention_loss = 0.5 * self.l1_alignment_loss(pred_mask, pred_mask_cf)
            return tuple(outs), tuple(outs_cf), pred_mask, mask_loss

        # === 测试阶段 ===
        else:
            if self.deep_stem:
                x = self.stem(x)
            else:
                x = self.conv1(x)
                x = self.norm1(x)
                x = self.relu(x)
            x = self.maxpool(x)
            outs = []
            outs_cf = []
            for i, layer_name in enumerate(self.res_layers):
                res_layer = getattr(self, layer_name)
                x = res_layer(x)
                if i in self.out_indices:
                    outs.append(x)

            pred_mask = self.fg_net(outs)
            mask_loss = None
            return tuple(outs), tuple(outs_cf), pred_mask, mask_loss

    def kl_alignment_loss(self, p_fog, p_cf, eps=1e-8):
        """
        p_fog: 雾图预测前景概率图, shape = [B, 1, H, W]
        p_cf:  清晰图预测前景概率图
        """
        p_fog = torch.clamp(torch.sigmoid(p_fog), eps, 1.0)
        p_cf = torch.clamp(torch.sigmoid(p_cf), eps, 1.0)

        # KL(p_fog || p_cf)
        loss = (p_fog * torch.log(p_fog / p_cf)).mean()

        return loss

    def js_alignment_loss(self, p_fog, p_cf, eps=1e-8):
        p_fog = torch.clamp(torch.sigmoid(p_fog), eps, 1)
        p_cf = torch.clamp(torch.sigmoid(p_cf), eps, 1)

        m = 0.5 * (p_fog + p_cf)

        loss = 0.5 * (p_fog * torch.log(p_fog / m) + p_cf * torch.log(p_cf / m))
        return loss.mean()

    def l1_alignment_loss(self, p_fog, p_cf):
        return F.l1_loss(p_fog, p_cf)

    def train(self, mode=True):
        """Convert the model into training mode while keep normalization layer
        freezed."""
        super(ResNet_FGCA, self).train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, _BatchNorm):
                    m.eval()

@MODELS.register_module()
class ResNet_FG(BaseModule):
    """ResNet backbone with foreground prediction.

    Args:
        depth (int): Depth of resnet, from {18, 34, 50, 101, 152}.
        stem_channels (int | None): Number of stem channels. If not specified,
            it will be the same as `base_channels`. Default: None.
        base_channels (int): Number of base channels of res layer. Default: 64.
        in_channels (int): Number of input image channels. Default: 3.
        num_stages (int): Resnet stages. Default: 4.
        strides (Sequence[int]): Strides of the first block of each stage.
        dilations (Sequence[int]): Dilation of each stage.
        out_indices (Sequence[int]): Output from which stages.
        style (str): `pytorch` or `caffe`. If set to "pytorch", the stride-two
            layer is the 3x3 conv layer, otherwise the stride-two layer is
            the first 1x1 conv layer.
        deep_stem (bool): Replace 7x7 conv in input stem with 3 3x3 conv
        avg_down (bool): Use AvgPool instead of stride conv when
            downsampling in the bottleneck.
        frozen_stages (int): Stages to be frozen (stop grad and set eval mode).
            -1 means not freezing any parameters.
        norm_cfg (dict): Dictionary to construct and config norm layer.
        norm_eval (bool): Whether to set norm layers to eval mode, namely,
            freeze running stats (mean and var). Note: Effect on Batch Norm
            and its variants only.
        plugins (list[dict]): List of plugins for stages, each dict contains:

            - cfg (dict, required): Cfg dict to build plugin.
            - position (str, required): Position inside block to insert
              plugin, options are 'after_conv1', 'after_conv2', 'after_conv3'.
            - stages (tuple[bool], optional): Stages to apply plugin, length
              should be same as 'num_stages'.
        with_cp (bool): Use checkpoint or not. Using checkpoint will save some
            memory while slowing down the training speed.
        zero_init_residual (bool): Whether to use zero init for last norm layer
            in resblocks to let them behave as identity.
        pretrained (str, optional): model pretrained path. Default: None
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None

    Example:
        >>> from mmdet.models import ResNet
        >>> import torch
        >>> self = ResNet(depth=18)
        >>> self.eval()
        >>> inputs = torch.rand(1, 3, 32, 32)
        >>> level_outputs = self.forward(inputs)
        >>> for level_out in level_outputs:
        ...     print(tuple(level_out.shape))
        (1, 64, 8, 8)
        (1, 128, 4, 4)
        (1, 256, 2, 2)
        (1, 512, 1, 1)
    """

    arch_settings = {
        18: (BasicBlock, (2, 2, 2, 2)),
        34: (BasicBlock, (3, 4, 6, 3)),
        50: (Bottleneck, (3, 4, 6, 3)),
        101: (Bottleneck, (3, 4, 23, 3)),
        152: (Bottleneck, (3, 8, 36, 3))
    }

    def __init__(self,
                 depth,
                 in_channels=3,
                 stem_channels=None,
                 base_channels=64,
                 bce_loss_weight=1,
                 num_stages=4,
                 strides=(1, 2, 2, 2),
                 dilations=(1, 1, 1, 1),
                 out_indices=(0, 1, 2, 3),
                 style='pytorch',
                 deep_stem=False,
                 avg_down=False,
                 frozen_stages=-1,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', requires_grad=True),
                 norm_eval=True,
                 dcn=None,
                 stage_with_dcn=(False, False, False, False),
                 plugins=None,
                 with_cp=False,
                 zero_init_residual=True,
                 pretrained=None,
                 init_cfg=None):
        super(ResNet_FG, self).__init__(init_cfg)
        self.bce_loss_weight = bce_loss_weight
        self.zero_init_residual = zero_init_residual
        if depth not in self.arch_settings:
            raise KeyError(f'invalid depth {depth} for resnet')

        block_init_cfg = None
        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be specified at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is None:
            if init_cfg is None:
                self.init_cfg = [
                    dict(type='Kaiming', layer='Conv2d'),
                    dict(
                        type='Constant',
                        val=1,
                        layer=['_BatchNorm', 'GroupNorm'])
                ]
                block = self.arch_settings[depth][0]
                if self.zero_init_residual:
                    if block is BasicBlock:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm2'))
                    elif block is Bottleneck:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm3'))
        else:
            raise TypeError('pretrained must be a str or None')

        self.depth = depth
        if stem_channels is None:
            stem_channels = base_channels
        self.stem_channels = stem_channels
        self.base_channels = base_channels
        self.num_stages = num_stages
        assert num_stages >= 1 and num_stages <= 4
        self.strides = strides
        self.dilations = dilations
        assert len(strides) == len(dilations) == num_stages
        self.out_indices = out_indices
        assert max(out_indices) < num_stages
        self.style = style
        self.deep_stem = deep_stem
        self.avg_down = avg_down
        self.frozen_stages = frozen_stages
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.with_cp = with_cp
        self.norm_eval = norm_eval
        self.dcn = dcn
        self.stage_with_dcn = stage_with_dcn
        if dcn is not None:
            assert len(stage_with_dcn) == num_stages
        self.plugins = plugins
        self.block, stage_blocks = self.arch_settings[depth]
        self.stage_blocks = stage_blocks[:num_stages]
        self.inplanes = stem_channels

        self._make_stem_layer(in_channels, stem_channels)

        self.res_layers = []
        for i, num_blocks in enumerate(self.stage_blocks):
            stride = strides[i]
            dilation = dilations[i]
            dcn = self.dcn if self.stage_with_dcn[i] else None
            if plugins is not None:
                stage_plugins = self.make_stage_plugins(plugins, i)
            else:
                stage_plugins = None
            planes = base_channels * 2**i
            res_layer = self.make_res_layer(
                block=self.block,
                inplanes=self.inplanes,
                planes=planes,
                num_blocks=num_blocks,
                stride=stride,
                dilation=dilation,
                style=self.style,
                avg_down=self.avg_down,
                with_cp=with_cp,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                dcn=dcn,
                plugins=stage_plugins,
                init_cfg=block_init_cfg)
            self.inplanes = planes * self.block.expansion
            layer_name = f'layer{i + 1}'
            self.add_module(layer_name, res_layer)
            self.res_layers.append(layer_name)

        if self.block is BasicBlock:
            expansion = 1
        else:
            expansion = 4

        in_channels_list = [
            base_channels * 2 ** i * expansion for i in range(self.num_stages)
        ]
        self.fg_net = FG_Net(in_channels_list=in_channels_list, mid_channels=128)

        # === 前景掩码损失 ===
        self.mask_loss_fn = nn.BCEWithLogitsLoss()

        self._freeze_stages()

        self.feat_dim = self.block.expansion * base_channels * 2**(
            len(self.stage_blocks) - 1)

    def make_stage_plugins(self, plugins, stage_idx):
        """Make plugins for ResNet ``stage_idx`` th stage.

        Currently we support to insert ``context_block``,
        ``empirical_attention_block``, ``nonlocal_block`` into the backbone
        like ResNet/ResNeXt. They could be inserted after conv1/conv2/conv3 of
        Bottleneck.

        An example of plugins format could be:

        Examples:
            >>> plugins=[
            ...     dict(cfg=dict(type='xxx', arg1='xxx'),
            ...          stages=(False, True, True, True),
            ...          position='after_conv2'),
            ...     dict(cfg=dict(type='yyy'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3'),
            ...     dict(cfg=dict(type='zzz', postfix='1'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3'),
            ...     dict(cfg=dict(type='zzz', postfix='2'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3')
            ... ]
            >>> self = ResNet(depth=18)
            >>> stage_plugins = self.make_stage_plugins(plugins, 0)
            >>> assert len(stage_plugins) == 3

        Suppose ``stage_idx=0``, the structure of blocks in the stage would be:

        .. code-block:: none

            conv1-> conv2->conv3->yyy->zzz1->zzz2

        Suppose 'stage_idx=1', the structure of blocks in the stage would be:

        .. code-block:: none

            conv1-> conv2->xxx->conv3->yyy->zzz1->zzz2

        If stages is missing, the plugin would be applied to all stages.

        Args:
            plugins (list[dict]): List of plugins cfg to build. The postfix is
                required if multiple same type plugins are inserted.
            stage_idx (int): Index of stage to build

        Returns:
            list[dict]: Plugins for current stage
        """
        stage_plugins = []
        for plugin in plugins:
            plugin = plugin.copy()
            stages = plugin.pop('stages', None)
            assert stages is None or len(stages) == self.num_stages
            # whether to insert plugin into current stage
            if stages is None or stages[stage_idx]:
                stage_plugins.append(plugin)

        return stage_plugins

    def make_res_layer(self, **kwargs):
        """Pack all blocks in a stage into a ``ResLayer``."""
        return ResLayer(**kwargs)

    @property
    def norm1(self):
        """nn.Module: the normalization layer named "norm1" """
        return getattr(self, self.norm1_name)

    def _make_stem_layer(self, in_channels, stem_channels):
        if self.deep_stem:
            self.stem = nn.Sequential(
                build_conv_layer(
                    self.conv_cfg,
                    in_channels,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels)[1],
                nn.ReLU(inplace=True))
        else:
            self.conv1 = build_conv_layer(
                self.conv_cfg,
                in_channels,
                stem_channels,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False)
            self.norm1_name, norm1 = build_norm_layer(
                self.norm_cfg, stem_channels, postfix=1)
            self.add_module(self.norm1_name, norm1)
            self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            if self.deep_stem:
                self.stem.eval()
                for param in self.stem.parameters():
                    param.requires_grad = False
            else:
                self.norm1.eval()
                for m in [self.conv1, self.norm1]:
                    for param in m.parameters():
                        param.requires_grad = False

        for i in range(1, self.frozen_stages + 1):
            m = getattr(self, f'layer{i}')
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

    def forward(self, x):
        """Forward function."""
        if x.dim() == 5:
            fg_mask_gt = x[1].mean(dim=1, keepdim=True) / 255
            if self.deep_stem:
                x = self.stem(x[0])
            else:
                x = self.conv1(x[0])
                x = self.norm1(x)
                x = self.relu(x)
            x = self.maxpool(x)
            outs = []
            for i, layer_name in enumerate(self.res_layers):
                res_layer = getattr(self, layer_name)
                x = res_layer(x)
                if i in self.out_indices:
                    outs.append(x)

            # === 计算前景预测结果 ===
            pred_mask = self.fg_net(outs)

        # === 训练阶段计算损失 ===
            fg_mask_gt = F.interpolate(fg_mask_gt, size=pred_mask.shape[-2:], mode='bilinear', align_corners=False)
            # pred_mask = F.interpolate(pred_mask, size=fg_mask_gt.shape[-2:], mode='bilinear', align_corners=False)
            mask_loss = self.mask_loss_fn(pred_mask, fg_mask_gt) * self.bce_loss_weight
            return tuple(outs), pred_mask, mask_loss

        # === 测试阶段 ===
        else:
            if self.deep_stem:
                x = self.stem(x)
            else:
                x = self.conv1(x)
                x = self.norm1(x)
                x = self.relu(x)
            x = self.maxpool(x)
            outs = []
            for i, layer_name in enumerate(self.res_layers):
                res_layer = getattr(self, layer_name)
                x = res_layer(x)
                if i in self.out_indices:
                    outs.append(x)

            pred_mask = self.fg_net(outs)
            mask_loss = None
            return tuple(outs), pred_mask, mask_loss


    def train(self, mode=True):
        """Convert the model into training mode while keep normalization layer
        freezed."""
        super(ResNet_FG, self).train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, _BatchNorm):
                    m.eval()


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, ks=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, ks, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        # in_ch: from lower-resolution (after upsample)
        # skip_ch: channels from skip connection (already reduced to mid)
        self.conv1 = ConvBNReLU(in_ch + skip_ch, out_ch)
        self.conv2 = ConvBNReLU(out_ch, out_ch)
    def forward(self, x, skip):
        # x: low-res feature (will be upsampled by factor 2)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x

class UpNoSkip(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            ConvBNReLU(in_ch, out_ch)
        )

    def forward(self, x):
        return self.block(x)

class FG_UNetDecoder(nn.Module):
    """
    True UNet-style foreground decoder with encoder-decoder skip connections.
    Encoder features: [C2, C3, C4, C5] from ResNet
    """
    def __init__(self, in_channels_list, mid_channels=256):
        super().__init__()
        assert len(in_channels_list) == 4, "Expect [C2, C3, C4, C5]"

        # -------- Encoder channel reduction --------
        self.reduce_c2 = ConvBNReLU(in_channels_list[0], mid_channels)
        self.reduce_c3 = ConvBNReLU(in_channels_list[1], mid_channels)
        self.reduce_c4 = ConvBNReLU(in_channels_list[2], mid_channels)
        self.reduce_c5 = ConvBNReLU(in_channels_list[3], mid_channels)

        # -------- Decoder (UNet-style) --------
        self.up4 = UpBlock(
            in_ch=mid_channels,
            skip_ch=mid_channels,
            out_ch=mid_channels
        )  # C5 -> C4

        self.up3 = UpBlock(
            in_ch=mid_channels,
            skip_ch=mid_channels,
            out_ch=mid_channels
        )  # C4 -> C3

        self.up2 = UpBlock(
            in_ch=mid_channels,
            skip_ch=mid_channels,
            out_ch=mid_channels // 2
        )  # C3 -> C2

        # final up to input resolution
        # pure upsampling (no skip)
        self.up1 = UpNoSkip(mid_channels // 2, mid_channels // 4)  # 1/4 → 1/2
        self.up0 = UpNoSkip(mid_channels // 4, mid_channels // 8)  # 1/2 → 1

        # -------- Prediction head --------
        self.pred = nn.Conv2d(mid_channels // 8, 1, kernel_size=1)

    def forward(self, features):
        """
        Args:
            features: list of encoder features [C2, C3, C4, C5]
        Returns:
            pred_mask: [B, 1, H, W]
        """
        c2, c3, c4, c5 = features

        # -------- reduce channels --------
        c2 = self.reduce_c2(c2)  # H/4
        c3 = self.reduce_c3(c3)  # H/8
        c4 = self.reduce_c4(c4)  # H/16
        c5 = self.reduce_c5(c5)  # H/32

        # -------- decoder with skip connections --------
        d4 = self.up4(c5, c4)
        d3 = self.up3(d4, c3)
        d2 = self.up2(d3, c2)

        d1 = self.up1(d2)
        d0 = self.up0(d1)

        return self.pred(d0)  # [B, 1, H, W]


@MODELS.register_module()
class ResNet_FG_Unet(BaseModule):
    """ResNet backbone with foreground prediction.

    Args:
        depth (int): Depth of resnet, from {18, 34, 50, 101, 152}.
        stem_channels (int | None): Number of stem channels. If not specified,
            it will be the same as `base_channels`. Default: None.
        base_channels (int): Number of base channels of res layer. Default: 64.
        in_channels (int): Number of input image channels. Default: 3.
        num_stages (int): Resnet stages. Default: 4.
        strides (Sequence[int]): Strides of the first block of each stage.
        dilations (Sequence[int]): Dilation of each stage.
        out_indices (Sequence[int]): Output from which stages.
        style (str): `pytorch` or `caffe`. If set to "pytorch", the stride-two
            layer is the 3x3 conv layer, otherwise the stride-two layer is
            the first 1x1 conv layer.
        deep_stem (bool): Replace 7x7 conv in input stem with 3 3x3 conv
        avg_down (bool): Use AvgPool instead of stride conv when
            downsampling in the bottleneck.
        frozen_stages (int): Stages to be frozen (stop grad and set eval mode).
            -1 means not freezing any parameters.
        norm_cfg (dict): Dictionary to construct and config norm layer.
        norm_eval (bool): Whether to set norm layers to eval mode, namely,
            freeze running stats (mean and var). Note: Effect on Batch Norm
            and its variants only.
        plugins (list[dict]): List of plugins for stages, each dict contains:

            - cfg (dict, required): Cfg dict to build plugin.
            - position (str, required): Position inside block to insert
              plugin, options are 'after_conv1', 'after_conv2', 'after_conv3'.
            - stages (tuple[bool], optional): Stages to apply plugin, length
              should be same as 'num_stages'.
        with_cp (bool): Use checkpoint or not. Using checkpoint will save some
            memory while slowing down the training speed.
        zero_init_residual (bool): Whether to use zero init for last norm layer
            in resblocks to let them behave as identity.
        pretrained (str, optional): model pretrained path. Default: None
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None

    Example:
        >>> from mmdet.models import ResNet
        >>> import torch
        >>> self = ResNet(depth=18)
        >>> self.eval()
        >>> inputs = torch.rand(1, 3, 32, 32)
        >>> level_outputs = self.forward(inputs)
        >>> for level_out in level_outputs:
        ...     print(tuple(level_out.shape))
        (1, 64, 8, 8)
        (1, 128, 4, 4)
        (1, 256, 2, 2)
        (1, 512, 1, 1)
    """

    arch_settings = {
        18: (BasicBlock, (2, 2, 2, 2)),
        34: (BasicBlock, (3, 4, 6, 3)),
        50: (Bottleneck, (3, 4, 6, 3)),
        101: (Bottleneck, (3, 4, 23, 3)),
        152: (Bottleneck, (3, 8, 36, 3))
    }

    def __init__(self,
                 depth,
                 in_channels=3,
                 stem_channels=None,
                 base_channels=64,
                 bce_loss_weight=1,
                 num_stages=4,
                 strides=(1, 2, 2, 2),
                 dilations=(1, 1, 1, 1),
                 out_indices=(0, 1, 2, 3),
                 style='pytorch',
                 deep_stem=False,
                 avg_down=False,
                 frozen_stages=-1,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', requires_grad=True),
                 norm_eval=True,
                 dcn=None,
                 stage_with_dcn=(False, False, False, False),
                 plugins=None,
                 with_cp=False,
                 zero_init_residual=True,
                 pretrained=None,
                 init_cfg=None):
        super(ResNet_FG_Unet, self).__init__(init_cfg)
        self.bce_loss_weight = bce_loss_weight
        self.zero_init_residual = zero_init_residual
        if depth not in self.arch_settings:
            raise KeyError(f'invalid depth {depth} for resnet')

        block_init_cfg = None
        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be specified at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is None:
            if init_cfg is None:
                self.init_cfg = [
                    dict(type='Kaiming', layer='Conv2d'),
                    dict(
                        type='Constant',
                        val=1,
                        layer=['_BatchNorm', 'GroupNorm'])
                ]
                block = self.arch_settings[depth][0]
                if self.zero_init_residual:
                    if block is BasicBlock:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm2'))
                    elif block is Bottleneck:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm3'))
        else:
            raise TypeError('pretrained must be a str or None')

        self.depth = depth
        if stem_channels is None:
            stem_channels = base_channels
        self.stem_channels = stem_channels
        self.base_channels = base_channels
        self.num_stages = num_stages
        assert num_stages >= 1 and num_stages <= 4
        self.strides = strides
        self.dilations = dilations
        assert len(strides) == len(dilations) == num_stages
        self.out_indices = out_indices
        assert max(out_indices) < num_stages
        self.style = style
        self.deep_stem = deep_stem
        self.avg_down = avg_down
        self.frozen_stages = frozen_stages
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.with_cp = with_cp
        self.norm_eval = norm_eval
        self.dcn = dcn
        self.stage_with_dcn = stage_with_dcn
        if dcn is not None:
            assert len(stage_with_dcn) == num_stages
        self.plugins = plugins
        self.block, stage_blocks = self.arch_settings[depth]
        self.stage_blocks = stage_blocks[:num_stages]
        self.inplanes = stem_channels

        self._make_stem_layer(in_channels, stem_channels)

        self.res_layers = []
        for i, num_blocks in enumerate(self.stage_blocks):
            stride = strides[i]
            dilation = dilations[i]
            dcn = self.dcn if self.stage_with_dcn[i] else None
            if plugins is not None:
                stage_plugins = self.make_stage_plugins(plugins, i)
            else:
                stage_plugins = None
            planes = base_channels * 2**i
            res_layer = self.make_res_layer(
                block=self.block,
                inplanes=self.inplanes,
                planes=planes,
                num_blocks=num_blocks,
                stride=stride,
                dilation=dilation,
                style=self.style,
                avg_down=self.avg_down,
                with_cp=with_cp,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                dcn=dcn,
                plugins=stage_plugins,
                init_cfg=block_init_cfg)
            self.inplanes = planes * self.block.expansion
            layer_name = f'layer{i + 1}'
            self.add_module(layer_name, res_layer)
            self.res_layers.append(layer_name)

        if self.block is BasicBlock:
            expansion = 1
        else:
            expansion = 4

        in_channels_list = [
            base_channels * 2 ** i * expansion for i in range(self.num_stages)
        ]
        # self.fg_net = FG_Net(in_channels_list=in_channels_list, mid_channels=128)

        self.fg_net = FG_UNetDecoder(in_channels_list=in_channels_list, mid_channels=256)

        # === 前景掩码损失 ===
        self.mask_loss_fn = nn.BCEWithLogitsLoss()

        self._freeze_stages()

        self.feat_dim = self.block.expansion * base_channels * 2**(
            len(self.stage_blocks) - 1)

    def make_stage_plugins(self, plugins, stage_idx):
        """Make plugins for ResNet ``stage_idx`` th stage.

        Currently we support to insert ``context_block``,
        ``empirical_attention_block``, ``nonlocal_block`` into the backbone
        like ResNet/ResNeXt. They could be inserted after conv1/conv2/conv3 of
        Bottleneck.

        An example of plugins format could be:

        Examples:
            >>> plugins=[
            ...     dict(cfg=dict(type='xxx', arg1='xxx'),
            ...          stages=(False, True, True, True),
            ...          position='after_conv2'),
            ...     dict(cfg=dict(type='yyy'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3'),
            ...     dict(cfg=dict(type='zzz', postfix='1'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3'),
            ...     dict(cfg=dict(type='zzz', postfix='2'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3')
            ... ]
            >>> self = ResNet(depth=18)
            >>> stage_plugins = self.make_stage_plugins(plugins, 0)
            >>> assert len(stage_plugins) == 3

        Suppose ``stage_idx=0``, the structure of blocks in the stage would be:

        .. code-block:: none

            conv1-> conv2->conv3->yyy->zzz1->zzz2

        Suppose 'stage_idx=1', the structure of blocks in the stage would be:

        .. code-block:: none

            conv1-> conv2->xxx->conv3->yyy->zzz1->zzz2

        If stages is missing, the plugin would be applied to all stages.

        Args:
            plugins (list[dict]): List of plugins cfg to build. The postfix is
                required if multiple same type plugins are inserted.
            stage_idx (int): Index of stage to build

        Returns:
            list[dict]: Plugins for current stage
        """
        stage_plugins = []
        for plugin in plugins:
            plugin = plugin.copy()
            stages = plugin.pop('stages', None)
            assert stages is None or len(stages) == self.num_stages
            # whether to insert plugin into current stage
            if stages is None or stages[stage_idx]:
                stage_plugins.append(plugin)

        return stage_plugins

    def make_res_layer(self, **kwargs):
        """Pack all blocks in a stage into a ``ResLayer``."""
        return ResLayer(**kwargs)

    @property
    def norm1(self):
        """nn.Module: the normalization layer named "norm1" """
        return getattr(self, self.norm1_name)

    def _make_stem_layer(self, in_channels, stem_channels):
        if self.deep_stem:
            self.stem = nn.Sequential(
                build_conv_layer(
                    self.conv_cfg,
                    in_channels,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels)[1],
                nn.ReLU(inplace=True))
        else:
            self.conv1 = build_conv_layer(
                self.conv_cfg,
                in_channels,
                stem_channels,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False)
            self.norm1_name, norm1 = build_norm_layer(
                self.norm_cfg, stem_channels, postfix=1)
            self.add_module(self.norm1_name, norm1)
            self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            if self.deep_stem:
                self.stem.eval()
                for param in self.stem.parameters():
                    param.requires_grad = False
            else:
                self.norm1.eval()
                for m in [self.conv1, self.norm1]:
                    for param in m.parameters():
                        param.requires_grad = False

        for i in range(1, self.frozen_stages + 1):
            m = getattr(self, f'layer{i}')
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

    # 可选：Dice Loss（简洁实现）
    def dice_loss(self, pred, target, eps=1e-6):
        # pred: sigmoid logits already applied (probabilities)
        # target: binary 0/1
        pred = torch.sigmoid(pred)
        pred = pred.contiguous().view(pred.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)
        intersection = (pred * target).sum(dim=1)
        union = pred.sum(dim=1) + target.sum(dim=1)
        loss = 1 - (2 * intersection + eps) / (union + eps)
        return loss.mean()

    def forward(self, x):
        """Forward function."""
        if x.dim() == 5:
            fg_mask_gt = x[1].mean(dim=1, keepdim=True) / 255
            if self.deep_stem:
                x = self.stem(x[0])
            else:
                x = self.conv1(x[0])
                x = self.norm1(x)
                x = self.relu(x)
            x = self.maxpool(x)
            outs = []
            for i, layer_name in enumerate(self.res_layers):
                res_layer = getattr(self, layer_name)
                x = res_layer(x)
                if i in self.out_indices:
                    outs.append(x)

            # === 计算前景预测结果 ===
            pred_mask = self.fg_net(outs)

        # === 训练阶段计算损失 ===
        #     fg_mask_gt = F.interpolate(fg_mask_gt, size=pred_mask.shape[-2:], mode='bilinear', align_corners=False)
            # pred_mask = F.interpolate(pred_mask, size=fg_mask_gt.shape[-2:], mode='bilinear', align_corners=False)
            dice_loss = self.dice_loss(pred_mask, fg_mask_gt)
            mask_loss = (self.mask_loss_fn(pred_mask, fg_mask_gt) + 0.1 * dice_loss) * self.bce_loss_weight

            return tuple(outs), pred_mask, mask_loss

        # === 测试阶段 ===
        else:
            if self.deep_stem:
                x = self.stem(x)
            else:
                x = self.conv1(x)
                x = self.norm1(x)
                x = self.relu(x)
            x = self.maxpool(x)
            outs = []
            for i, layer_name in enumerate(self.res_layers):
                res_layer = getattr(self, layer_name)
                x = res_layer(x)
                if i in self.out_indices:
                    outs.append(x)

            pred_mask = self.fg_net(outs)
            mask_loss = None
            return tuple(outs), pred_mask, mask_loss


    def train(self, mode=True):
        """Convert the model into training mode while keep normalization layer
        freezed."""
        super(ResNet_FG_Unet, self).train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, _BatchNorm):
                    m.eval()


@MODELS.register_module()
class ResNet_FGFI(BaseModule):
    """ResNet backbone with foreground prediction.

    Args:
        depth (int): Depth of resnet, from {18, 34, 50, 101, 152}.
        stem_channels (int | None): Number of stem channels. If not specified,
            it will be the same as `base_channels`. Default: None.
        base_channels (int): Number of base channels of res layer. Default: 64.
        in_channels (int): Number of input image channels. Default: 3.
        num_stages (int): Resnet stages. Default: 4.
        strides (Sequence[int]): Strides of the first block of each stage.
        dilations (Sequence[int]): Dilation of each stage.
        out_indices (Sequence[int]): Output from which stages.
        style (str): `pytorch` or `caffe`. If set to "pytorch", the stride-two
            layer is the 3x3 conv layer, otherwise the stride-two layer is
            the first 1x1 conv layer.
        deep_stem (bool): Replace 7x7 conv in input stem with 3 3x3 conv
        avg_down (bool): Use AvgPool instead of stride conv when
            downsampling in the bottleneck.
        frozen_stages (int): Stages to be frozen (stop grad and set eval mode).
            -1 means not freezing any parameters.
        norm_cfg (dict): Dictionary to construct and config norm layer.
        norm_eval (bool): Whether to set norm layers to eval mode, namely,
            freeze running stats (mean and var). Note: Effect on Batch Norm
            and its variants only.
        plugins (list[dict]): List of plugins for stages, each dict contains:

            - cfg (dict, required): Cfg dict to build plugin.
            - position (str, required): Position inside block to insert
              plugin, options are 'after_conv1', 'after_conv2', 'after_conv3'.
            - stages (tuple[bool], optional): Stages to apply plugin, length
              should be same as 'num_stages'.
        with_cp (bool): Use checkpoint or not. Using checkpoint will save some
            memory while slowing down the training speed.
        zero_init_residual (bool): Whether to use zero init for last norm layer
            in resblocks to let them behave as identity.
        pretrained (str, optional): model pretrained path. Default: None
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None

    Example:
        >>> from mmdet.models import ResNet
        >>> import torch
        >>> self = ResNet(depth=18)
        >>> self.eval()
        >>> inputs = torch.rand(1, 3, 32, 32)
        >>> level_outputs = self.forward(inputs)
        >>> for level_out in level_outputs:
        ...     print(tuple(level_out.shape))
        (1, 64, 8, 8)
        (1, 128, 4, 4)
        (1, 256, 2, 2)
        (1, 512, 1, 1)
    """

    arch_settings = {
        18: (BasicBlock, (2, 2, 2, 2)),
        34: (BasicBlock, (3, 4, 6, 3)),
        50: (Bottleneck, (3, 4, 6, 3)),
        101: (Bottleneck, (3, 4, 23, 3)),
        152: (Bottleneck, (3, 8, 36, 3))
    }

    def __init__(self,
                 depth,
                 in_channels=3,
                 stem_channels=None,
                 base_channels=64,
                 bce_loss_weight=0.1,
                 num_stages=4,
                 strides=(1, 2, 2, 2),
                 dilations=(1, 1, 1, 1),
                 out_indices=(0, 1, 2, 3),
                 style='pytorch',
                 deep_stem=False,
                 avg_down=False,
                 frozen_stages=-1,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', requires_grad=True),
                 norm_eval=True,
                 dcn=None,
                 stage_with_dcn=(False, False, False, False),
                 plugins=None,
                 with_cp=False,
                 zero_init_residual=True,
                 pretrained=None,
                 init_cfg=None):
        super(ResNet_FGFI, self).__init__(init_cfg)
        self.bce_loss_weight = bce_loss_weight
        self.zero_init_residual = zero_init_residual
        if depth not in self.arch_settings:
            raise KeyError(f'invalid depth {depth} for resnet')

        block_init_cfg = None
        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be specified at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is None:
            if init_cfg is None:
                self.init_cfg = [
                    dict(type='Kaiming', layer='Conv2d'),
                    dict(
                        type='Constant',
                        val=1,
                        layer=['_BatchNorm', 'GroupNorm'])
                ]
                block = self.arch_settings[depth][0]
                if self.zero_init_residual:
                    if block is BasicBlock:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm2'))
                    elif block is Bottleneck:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm3'))
        else:
            raise TypeError('pretrained must be a str or None')

        self.depth = depth
        if stem_channels is None:
            stem_channels = base_channels
        self.stem_channels = stem_channels
        self.base_channels = base_channels
        self.num_stages = num_stages
        assert num_stages >= 1 and num_stages <= 4
        self.strides = strides
        self.dilations = dilations
        assert len(strides) == len(dilations) == num_stages
        self.out_indices = out_indices
        assert max(out_indices) < num_stages
        self.style = style
        self.deep_stem = deep_stem
        self.avg_down = avg_down
        self.frozen_stages = frozen_stages
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.with_cp = with_cp
        self.norm_eval = norm_eval
        self.dcn = dcn
        self.stage_with_dcn = stage_with_dcn
        if dcn is not None:
            assert len(stage_with_dcn) == num_stages
        self.plugins = plugins
        self.block, stage_blocks = self.arch_settings[depth]
        self.stage_blocks = stage_blocks[:num_stages]
        self.inplanes = stem_channels

        self._make_stem_layer(in_channels, stem_channels)

        self.res_layers = []
        for i, num_blocks in enumerate(self.stage_blocks):
            stride = strides[i]
            dilation = dilations[i]
            dcn = self.dcn if self.stage_with_dcn[i] else None
            if plugins is not None:
                stage_plugins = self.make_stage_plugins(plugins, i)
            else:
                stage_plugins = None
            planes = base_channels * 2**i
            res_layer = self.make_res_layer(
                block=self.block,
                inplanes=self.inplanes,
                planes=planes,
                num_blocks=num_blocks,
                stride=stride,
                dilation=dilation,
                style=self.style,
                avg_down=self.avg_down,
                with_cp=with_cp,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                dcn=dcn,
                plugins=stage_plugins,
                init_cfg=block_init_cfg)
            self.inplanes = planes * self.block.expansion
            layer_name = f'layer{i + 1}'
            self.add_module(layer_name, res_layer)
            self.res_layers.append(layer_name)

        if self.block is BasicBlock:
            expansion = 1
        else:
            expansion = 4

        in_channels_list = [
            base_channels * 2 ** i * expansion for i in range(self.num_stages)
        ]
        self.fg_net = FG_Net(in_channels_list=in_channels_list, mid_channels=128)
        self.interv = FeatureIntervention(mode='mul', alpha=1.0)

        # === 前景掩码损失 ===
        self.mask_loss_fn = nn.BCEWithLogitsLoss()

        self._freeze_stages()

        self.feat_dim = self.block.expansion * base_channels * 2**(
            len(self.stage_blocks) - 1)

    def make_stage_plugins(self, plugins, stage_idx):
        """Make plugins for ResNet ``stage_idx`` th stage.

        Currently we support to insert ``context_block``,
        ``empirical_attention_block``, ``nonlocal_block`` into the backbone
        like ResNet/ResNeXt. They could be inserted after conv1/conv2/conv3 of
        Bottleneck.

        An example of plugins format could be:

        Examples:
            >>> plugins=[
            ...     dict(cfg=dict(type='xxx', arg1='xxx'),
            ...          stages=(False, True, True, True),
            ...          position='after_conv2'),
            ...     dict(cfg=dict(type='yyy'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3'),
            ...     dict(cfg=dict(type='zzz', postfix='1'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3'),
            ...     dict(cfg=dict(type='zzz', postfix='2'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3')
            ... ]
            >>> self = ResNet(depth=18)
            >>> stage_plugins = self.make_stage_plugins(plugins, 0)
            >>> assert len(stage_plugins) == 3

        Suppose ``stage_idx=0``, the structure of blocks in the stage would be:

        .. code-block:: none

            conv1-> conv2->conv3->yyy->zzz1->zzz2

        Suppose 'stage_idx=1', the structure of blocks in the stage would be:

        .. code-block:: none

            conv1-> conv2->xxx->conv3->yyy->zzz1->zzz2

        If stages is missing, the plugin would be applied to all stages.

        Args:
            plugins (list[dict]): List of plugins cfg to build. The postfix is
                required if multiple same type plugins are inserted.
            stage_idx (int): Index of stage to build

        Returns:
            list[dict]: Plugins for current stage
        """
        stage_plugins = []
        for plugin in plugins:
            plugin = plugin.copy()
            stages = plugin.pop('stages', None)
            assert stages is None or len(stages) == self.num_stages
            # whether to insert plugin into current stage
            if stages is None or stages[stage_idx]:
                stage_plugins.append(plugin)

        return stage_plugins

    def make_res_layer(self, **kwargs):
        """Pack all blocks in a stage into a ``ResLayer``."""
        return ResLayer(**kwargs)

    @property
    def norm1(self):
        """nn.Module: the normalization layer named "norm1" """
        return getattr(self, self.norm1_name)

    def _make_stem_layer(self, in_channels, stem_channels):
        if self.deep_stem:
            self.stem = nn.Sequential(
                build_conv_layer(
                    self.conv_cfg,
                    in_channels,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels)[1],
                nn.ReLU(inplace=True))
        else:
            self.conv1 = build_conv_layer(
                self.conv_cfg,
                in_channels,
                stem_channels,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False)
            self.norm1_name, norm1 = build_norm_layer(
                self.norm_cfg, stem_channels, postfix=1)
            self.add_module(self.norm1_name, norm1)
            self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            if self.deep_stem:
                self.stem.eval()
                for param in self.stem.parameters():
                    param.requires_grad = False
            else:
                self.norm1.eval()
                for m in [self.conv1, self.norm1]:
                    for param in m.parameters():
                        param.requires_grad = False

        for i in range(1, self.frozen_stages + 1):
            m = getattr(self, f'layer{i}')
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

    def forward(self, x):
        """Forward function."""
        if x.dim() == 5:
            fg_mask_gt = x[1].mean(dim=1, keepdim=True) / 255
            if self.deep_stem:
                x = self.stem(x[0])
            else:
                x = self.conv1(x[0])
                x = self.norm1(x)
                x = self.relu(x)
            x = self.maxpool(x)
            outs = []
            for i, layer_name in enumerate(self.res_layers):
                res_layer = getattr(self, layer_name)
                x = res_layer(x)
                if i in self.out_indices:
                    outs.append(x)

            # === 计算前景预测结果 ===
            pred_mask = self.fg_net(outs)

            # === 对backbone特征进行前景增强的干预
            outs = self.interv(outs, pred_mask)

            # === 训练阶段计算损失 ===
            fg_mask_gt = F.interpolate(fg_mask_gt, size=pred_mask.shape[-2:], mode='bilinear', align_corners=False)
            mask_loss = self.mask_loss_fn(pred_mask, fg_mask_gt)
            return tuple(outs), pred_mask, mask_loss

        # === 测试阶段 ===
        else:
            if self.deep_stem:
                x = self.stem(x)
            else:
                x = self.conv1(x)
                x = self.norm1(x)
                x = self.relu(x)
            x = self.maxpool(x)
            outs = []
            for i, layer_name in enumerate(self.res_layers):
                res_layer = getattr(self, layer_name)
                x = res_layer(x)
                if i in self.out_indices:
                    outs.append(x)

            pred_mask = self.fg_net(outs)
            mask_loss = None
            return tuple(outs), pred_mask, mask_loss


    def train(self, mode=True):
        """Convert the model into training mode while keep normalization layer
        freezed."""
        super(ResNet_FGFI, self).train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, _BatchNorm):
                    m.eval()


@MODELS.register_module()
class ResNet_ST(BaseModule):
    """
    ResNet backbone + online DINOv2 intermediate-feature alignment (C2-C4 <-> VLM shallow/mid layers).
    前景分支（FG_Net）已移除（按你的要求）。
    """

    arch_settings = {
        18: (BasicBlock, (2, 2, 2, 2)),
        34: (BasicBlock, (3, 4, 6, 3)),
        50: (Bottleneck, (3, 4, 6, 3)),
        101: (Bottleneck, (3, 4, 23, 3)),
        152: (Bottleneck, (3, 8, 36, 3))
    }

    def __init__(self,
                 depth,
                 in_channels=3,
                 stem_channels=None,
                 base_channels=64,
                 # VLM / alignment args
                 vlm_name="facebook/dinov2-with-registers-large",  # 可改为 facebook/dinov2-large 等 HF 名称
                 align_loss_weight=1.0,
                 align_layer_weights=None,  # e.g. [0.8,1.5,1.5] for C2,C3,C4
                 align_target_layers=None,   # override auto layer selection
                 align_dim_map='vlm',        # 'vlm' means map backbone -> vlm_hidden_dim
                 num_stages=4,
                 strides=(1, 2, 2, 2),
                 dilations=(1, 1, 1, 1),
                 out_indices=(0, 1, 2, 3),
                 style='pytorch',
                 deep_stem=False,
                 avg_down=False,
                 frozen_stages=-1,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', requires_grad=True),
                 norm_eval=True,
                 dcn=None,
                 stage_with_dcn=(False, False, False, False),
                 plugins=None,
                 with_cp=False,
                 zero_init_residual=True,
                 pretrained=None,
                 init_cfg=None):
        super(ResNet_ST, self).__init__(init_cfg)
        self.zero_init_residual = zero_init_residual
        if depth not in self.arch_settings:
            raise KeyError(f'invalid depth {depth} for resnet')

        # --------- typical ResNet init (unchanged) ----------
        block_init_cfg = None
        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be specified at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is None:
            if init_cfg is None:
                self.init_cfg = [
                    dict(type='Kaiming', layer='Conv2d'),
                    dict(
                        type='Constant',
                        val=1,
                        layer=['_BatchNorm', 'GroupNorm'])
                ]
                block = self.arch_settings[depth][0]
                if self.zero_init_residual:
                    if block is BasicBlock:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm2'))
                    elif block is Bottleneck:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm3'))
        else:
            raise TypeError('pretrained must be a str or None')

        self.depth = depth
        if stem_channels is None:
            stem_channels = base_channels
        self.stem_channels = stem_channels
        self.base_channels = base_channels
        self.num_stages = num_stages
        assert num_stages >= 1 and num_stages <= 4
        self.strides = strides
        self.dilations = dilations
        assert len(strides) == len(dilations) == num_stages
        self.out_indices = out_indices
        assert max(out_indices) < num_stages
        self.style = style
        self.deep_stem = deep_stem
        self.avg_down = avg_down
        self.frozen_stages = frozen_stages
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.with_cp = with_cp
        self.norm_eval = norm_eval
        self.dcn = dcn
        self.stage_with_dcn = stage_with_dcn
        if dcn is not None:
            assert len(stage_with_dcn) == num_stages
        self.plugins = plugins
        self.block, stage_blocks = self.arch_settings[depth]
        self.stage_blocks = stage_blocks[:num_stages]
        self.inplanes = stem_channels

        self._make_stem_layer(in_channels, stem_channels)

        # build Res layers
        self.res_layers = []
        for i, num_blocks in enumerate(self.stage_blocks):
            stride = strides[i]
            dilation = dilations[i]
            dcn_layer = self.dcn if self.stage_with_dcn[i] else None
            if plugins is not None:
                stage_plugins = self.make_stage_plugins(plugins, i)
            else:
                stage_plugins = None
            planes = base_channels * 2**i
            res_layer = self.make_res_layer(
                block=self.block,
                inplanes=self.inplanes,
                planes=planes,
                num_blocks=num_blocks,
                stride=stride,
                dilation=dilation,
                style=self.style,
                avg_down=self.avg_down,
                with_cp=with_cp,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                dcn=dcn_layer,
                plugins=stage_plugins,
                init_cfg=block_init_cfg)
            self.inplanes = planes * self.block.expansion
            layer_name = f'layer{i + 1}'
            self.add_module(layer_name, res_layer)
            self.res_layers.append(layer_name)

        if self.block is BasicBlock:
            expansion = 1
        else:
            expansion = 4

        self._freeze_stages()

        self.feat_dim = self.block.expansion * base_channels * 2**(
            len(self.stage_blocks) - 1)



        # -----------------------------
        #  Setup DINOv2 (HuggingFace) - frozen
        # -----------------------------
        # load HF Dinov2 backbone (will produce hidden_states)
        # vlm_name examples: "facebook/dinov2-base", "facebook/dinov2-large",
        # "facebook/dinov2-with-registers-large" (choose model you have)
        self.vlm_name = vlm_name
        self.vlm = Dinov2Backbone.from_pretrained(vlm_name)
        # ensure frozen
        for p in self.vlm.parameters():
            p.requires_grad = False
        self.vlm.eval()

        # gather VLM config info
        self.vlm_hidden_dim = getattr(self.vlm.config, "hidden_size", self.vlm.config.hidden_size)
        # patch size (may be None for some configs; fallback to 14/16)
        self.vlm_patch_size = getattr(self.vlm.config, "patch_size", getattr(self.vlm.config, "patch_size", 14))
        # expected image size: try config.image_size, else use 518 as reasonable default
        self.vlm_img_size = getattr(self.vlm.config, "image_size", getattr(self.vlm.config, "image_size", 518))
        # number of transformer layers
        self.vlm_num_layers = getattr(self.vlm.config, "num_hidden_layers", getattr(self.vlm.config, "num_hidden_layers", None))
        if self.vlm_num_layers is None:
            # try other names
            self.vlm_num_layers = getattr(self.vlm.config, "num_hidden_layers", None)

        # -----------------------------
        #  Determine which VLM layers to use (shallow/mid1/mid2)
        # -----------------------------
        if align_target_layers is None:
            # choose 3 layers by quantiles of transformer depth
            L = self.vlm_num_layers
            assert L is not None, "Cannot determine VLM num layers from config."
            # idx_shallow = max(0, int(L * 0.2))    # e.g., ~ layer 2 for L=12
            # idx_mid1 = max(0, int(L * 0.45))
            # idx_mid2 = max(0, int(L * 0.7))
            idx_last = max(0, L)
            # hidden_states typically has embeddings for each layer; hidden_states[0] is embeddings after embedding layer,
            # and hidden_states[i] corresponds to layer i (1..L)
            # We'll pick these indices (they index into hidden_states, which includes embeddings)
            self.vlm_layer_indices = [idx_last]
        else:
            self.vlm_layer_indices = align_target_layers

        # -----------------------------
        #  Build backbone->VLM channel mappers for C2,C3,C4
        # -----------------------------
        in_channels_list = [
            base_channels * 2 ** i * expansion for i in range(self.num_stages)
        ]  # typically C2,C3,C4,C5 channels
        self.fog_global_pool = nn.AdaptiveAvgPool2d(1)
        self.fog_global_max_pool = nn.AdaptiveMaxPool2d(1)
        self.fog_mlp = nn.Sequential(
            nn.Linear(in_channels_list[-2], self.vlm_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.vlm_hidden_dim, self.vlm_hidden_dim)
        )
        # We only align C2,C3,C4 -> so take first three out_indices
        # map positions: outs list will correspond to out_indices order; we'll align first 3 of them to vlm layers
        # self.align_proj = nn.ModuleList()
        # # for i, c in enumerate(in_channels_list[-2]):  # C2,C3,C4
        #     # 1x1 conv: map c -> vlm_hidden_dim (no spatial down/up)
        #     # self.align_proj.append(nn.Conv2d(c, self.vlm_hidden_dim, kernel_size=1, bias=False))
        #
        # self.align_proj.append(nn.Conv2d(in_channels_list[-1], self.vlm_hidden_dim, kernel_size=1, bias=False))
        #
        # # optional bn + act after each mapping
        # self.align_bn = nn.ModuleList([nn.BatchNorm2d(self.vlm_hidden_dim) for _ in range(len(self.align_proj))])
        # self.align_act = nn.ReLU(inplace=True)

        # loss weights
        self.align_loss_weight = align_loss_weight
        # if align_layer_weights is None:
        #     # set larger weights for middle layers as you requested
        #     # self.align_layer_weights = [0.2, 0.4, 0.4]
        #     self.align_layer_weights = self.align_loss_weight
        # else:
        #     self.align_layer_weights = align_layer_weights

        self._freeze_stages()
        self.feat_dim = self.block.expansion * base_channels * 2**(len(self.stage_blocks) - 1)

    def make_stage_plugins(self, plugins, stage_idx):
        """Make plugins for ResNet ``stage_idx`` th stage.

        Currently we support to insert ``context_block``,
        ``empirical_attention_block``, ``nonlocal_block`` into the backbone
        like ResNet/ResNeXt. They could be inserted after conv1/conv2/conv3 of
        Bottleneck.

        An example of plugins format could be:

        Examples:
            >>> plugins=[
            ...     dict(cfg=dict(type='xxx', arg1='xxx'),
            ...          stages=(False, True, True, True),
            ...          position='after_conv2'),
            ...     dict(cfg=dict(type='yyy'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3'),
            ...     dict(cfg=dict(type='zzz', postfix='1'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3'),
            ...     dict(cfg=dict(type='zzz', postfix='2'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3')
            ... ]
            >>> self = ResNet(depth=18)
            >>> stage_plugins = self.make_stage_plugins(plugins, 0)
            >>> assert len(stage_plugins) == 3

        Suppose ``stage_idx=0``, the structure of blocks in the stage would be:

        .. code-block:: none

            conv1-> conv2->conv3->yyy->zzz1->zzz2

        Suppose 'stage_idx=1', the structure of blocks in the stage would be:

        .. code-block:: none

            conv1-> conv2->xxx->conv3->yyy->zzz1->zzz2

        If stages is missing, the plugin would be applied to all stages.

        Args:
            plugins (list[dict]): List of plugins cfg to build. The postfix is
                required if multiple same type plugins are inserted.
            stage_idx (int): Index of stage to build

        Returns:
            list[dict]: Plugins for current stage
        """
        stage_plugins = []
        for plugin in plugins:
            plugin = plugin.copy()
            stages = plugin.pop('stages', None)
            assert stages is None or len(stages) == self.num_stages
            # whether to insert plugin into current stage
            if stages is None or stages[stage_idx]:
                stage_plugins.append(plugin)

        return stage_plugins

    def make_res_layer(self, **kwargs):
        """Pack all blocks in a stage into a ``ResLayer``."""
        return ResLayer(**kwargs)

    @property
    def norm1(self):
        """nn.Module: the normalization layer named "norm1" """
        return getattr(self, self.norm1_name)

    def _make_stem_layer(self, in_channels, stem_channels):
        if self.deep_stem:
            self.stem = nn.Sequential(
                build_conv_layer(
                    self.conv_cfg,
                    in_channels,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels)[1],
                nn.ReLU(inplace=True))
        else:
            self.conv1 = build_conv_layer(
                self.conv_cfg,
                in_channels,
                stem_channels,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False)
            self.norm1_name, norm1 = build_norm_layer(
                self.norm_cfg, stem_channels, postfix=1)
            self.add_module(self.norm1_name, norm1)
            self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            if self.deep_stem:
                self.stem.eval()
                for param in self.stem.parameters():
                    param.requires_grad = False
            else:
                self.norm1.eval()
                for m in [self.conv1, self.norm1]:
                    for param in m.parameters():
                        param.requires_grad = False

        for i in range(1, self.frozen_stages + 1):
            m = getattr(self, f'layer{i}')
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

    def _preprocess_clean_for_vlm(self, clean_img):
        """
        clean_img: tensor [B,3,H,W], float in [0,1] (typical)
        Returns: pixel_values (B,3,vlm_img_size,vlm_img_size), normalized to VLM mean/std
        We do simple resize + normalize (same mean/std as ImageNet)
        """
        device = clean_img.device
        B = clean_img.shape[0]
        # resize to (vlm_img_size, vlm_img_size)
        if clean_img.shape[2] != self.vlm_img_size or clean_img.shape[3] != self.vlm_img_size:
            x = F.interpolate(clean_img, size=(self.vlm_img_size, self.vlm_img_size), mode='bilinear', align_corners=False)
        else:
            x = clean_img
        # assume input in [0,1]; normalize
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1,3,1,1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1,3,1,1)
        x = (x - mean) / std
        return x

    def _vlm_hidden_tokens_to_map(self, hidden_states_layer):
        """
        hidden_states_layer: Tensor [B, seq_len, D] including CLS token at pos 0 in most HF implementations.
        Returns: feature map [B, D, Hpatch, Wpatch] (no pooling, raw patch tokens).
        """
        # assume hidden_states_layer shape [B, seq_len, D]
        B, seq_len, D = hidden_states_layer.shape
        # exclude cls token if present (commonly at index 0)
        # heuristic: if seq_len is (img_size/patch_size)^2 + 1, then cls present.
        # compute expected patches for configured image size
        p = self.vlm_patch_size
        Hp = self.vlm_img_size // p
        Wp = Hp
        expected_patches = Hp * Wp
        if seq_len == expected_patches + 1:
            # tokens = hidden_states_layer[:, 1:, :]  # [B, P, D]
            cls_tokens = hidden_states_layer[:, 0, :]
        # elif seq_len == expected_patches:
        #     tokens = hidden_states_layer
        # else:
        #     # fallback: try to infer sqrt
        #     P = seq_len - 1 if seq_len > 1 else seq_len
        #     s = int(math.sqrt(P))
        #     if s * s == P:
        #         tokens = hidden_states_layer[:, -P:, :]
        #         Hp = Wp = s
        #     else:
        #         # last resort: reshape by nearest square
        #         s = int(math.sqrt(seq_len))
        #         tokens = hidden_states_layer[:, :s * s, :]
        #         Hp = Wp = s
        #
        # # reshape to [B, D, Hp, Wp]
        # B, P, D = tokens.shape
        # s = int(math.sqrt(P))
        # tokens = tokens[:, :s*s, :]  # ensure square
        # tokens_map = tokens.transpose(1, 2).reshape(B, D, s, s)  # [B, D, s, s]
        return cls_tokens

    # def compute_align_loss(self, backbone_outs, clean_img):
    #     """
    #     backbone_outs: tuple/list of backbone features (in out_indices order).
    #                    we expect at least 3 levels (we use first 3: C2,C3,C4)
    #                    each is [B,Ck,Hk,Wk]
    #     clean_img: Tensor [B,3,H,W] (raw clean image in 0-1 floats)
    #     Returns: scalar align loss
    #     """
    #     device = clean_img.device
    #     # B = clean_img.shape[0]
    #
    #     # 1) preprocess and forward through VLM -> get hidden_states
    #     pixel_values = self._preprocess_clean_for_vlm(clean_img)  # [B,3,vlm_img_size,vlm_img_size]
    #     # pass through vlm (outputs include hidden_states if model configured)
    #     with torch.no_grad():
    #         # ensure model returns hidden_states
    #         out = self.vlm(pixel_values=pixel_values, output_hidden_states=True)
    #         hidden_states = out.hidden_states  # tuple: len L+1, each [B, seq_len, D]
    #     # 2) extract chosen layers' token maps
    #     vlm_maps = []
    #     for li in self.vlm_layer_indices:
    #         # index into hidden_states (embedding or each layer). Hidden states can be (embedding, layer1, layer2,...)
    #         # ensure index within range
    #         idx = min(max(li, 0), len(hidden_states)-1)
    #         h = hidden_states[idx]  # [B, seq_len, D]
    #         # convert to map [B, D, Hp, Wp]
    #         tokens_map = self._vlm_hidden_tokens_to_map(h)  # [B, D, Hp, Wp]
    #         vlm_maps.append(tokens_map.to(device))
    #
    #     # 3) for each of first 3 backbone_outs (C2,C3,C4), map backbone channels -> vlm_hidden_dim and compute loss
    #     losses = []
    #     for i in range(min(1, len(backbone_outs))):
    #         fh = backbone_outs[-1]  # [B, Ck, Hk, Wk]
    #         proj = self.align_proj[i]
    #         bn = self.align_bn[i]
    #         # map to vlm dim
    #         z = proj(fh)           # [B, D, Hk, Wk]
    #         z = bn(z)
    #         z = self.align_act(z)
    #         # normalize per-channel vector
    #         # get corresponding vlm_map
    #         vlm_map = vlm_maps[i]  # [B, D, Hp, Wp]
    #         # interpolate vlm_map -> (Hk, Wk)
    #         # vlm_resized = F.interpolate(vlm_map, size=z.shape[-2:], mode='bilinear', align_corners=False)
    #         z_resized = F.interpolate(z, size=vlm_map.shape[-2:], mode='bilinear', align_corners=False)
    #         # now z and vlm_resized have shape [B, D, Hk, Wk]
    #         # compute cosine similarity per position
    #         # normalize along channel dim
    #         z_n = F.normalize(z_resized, dim=1)             # [B, D, H, W]
    #         v_n = F.normalize(vlm_map, dim=1)   # [B, D, H, W]
    #         # pointwise dot and mean
    #         cos = (z_n * v_n).sum(dim=1)            # [B, H, W] cosine values in [-1,1]
    #         loss_i = torch.mean(1.0 - cos)          # scalar
    #         losses.append(loss_i)
    #
    #     if len(losses) == 0:
    #         return torch.tensor(0., device=device)
    #     align_loss = torch.stack(losses).sum() * self.align_loss_weight
    #     return align_loss

    def compute_align_loss(self,
                           backbone_outs,
                           clean_img,
                           stored_alignmap_clean=None,
                           stored_alignmap_fog=None):
        """
        backbone_outs: your backbone normalized features list [C1, C2, C3, C4, C5]
        vlm_outputs: output from DINOv2-with-registers-large
        """

        pixel_values = self._preprocess_clean_for_vlm(clean_img)  # [B,3,vlm_img_size,vlm_img_size]
        # pass through vlm (outputs include hidden_states if model configured)
        with torch.no_grad():
            # ensure model returns hidden_states
            vlm_outputs = self.vlm(pixel_values=pixel_values, output_hidden_states=True)
        # ----------- 1. Clean 图像的 CLS token -----------
        last_hidden_layer_idx = -1
        layer_hidden_states = vlm_outputs.hidden_states[last_hidden_layer_idx]
        vlm_cls = self._vlm_hidden_tokens_to_map(layer_hidden_states)  # [B, D]
        vlm_cls = F.normalize(vlm_cls, dim=1)  # 归一化

        # ----------- 2. Fog 图像 backbone 的 C5 特征 -----------
        fh = backbone_outs[-2]  # C5: [B, C5, H, W]

        # global pooling → [B, C5]
        fog_vec_avg = self.fog_global_pool(fh).flatten(1)
        fog_vec_max = self.fog_global_max_pool(fh).flatten(1)

        pooled_fog_vec = fog_vec_max + fog_vec_avg

        # MLP → [B, D]
        fog_vec = self.fog_mlp(pooled_fog_vec)

        pooled_proj = F.linear(
            pooled_fog_vec,
            torch.eye(self.vlm_hidden_dim, device=pooled_fog_vec.device, dtype=pooled_fog_vec.dtype)[:,
            :pooled_fog_vec.shape[1]]
        ) if pooled_fog_vec.shape[1] != self.vlm_hidden_dim else pooled_fog_vec

        fog_vec = fog_vec + pooled_proj

        fog_vec = F.normalize(fog_vec, dim=1)

        # ----------- 3. Cosine loss 对齐 -----------
        cos_sim = (fog_vec * vlm_cls).sum(dim=1)  # [B]
        loss = (1 - cos_sim).mean() * self.align_loss_weight

        # ----------- 4. 存储用于 visualization（可选）-----------
        if stored_alignmap_clean is not None:
            stored_alignmap_clean.append(vlm_cls.detach().cpu())
            stored_alignmap_fog.append(fog_vec.detach().cpu())

        return loss

    def forward(self, x):
        """
        x: either Tensor [B,3,H,W] in test, or a custom container in train:
           we follow your previous convention: if x.dim()==5 or x is tuple/list:
           - x[0] : fog image tensor [B,3,H,W]
           - x[1] : (optionally) placeholder, ignored (previously mask)
           - x[2] : clean image tensor [B,3,H,W]  <-- used to extract VLM features online
        Returns:
           tuple(outs...), align_loss (or None)
        """
        # support both patterns: if input is tuple/list or 5D tensor
        is_train_like = isinstance(x, (list, tuple)) or x.dim() > 4

        if is_train_like:
            img_h = x[0]  # fog image
            clean_img = x[1]
        else:
            img_h = x

        # backbone forward (standard)
        if self.deep_stem:
            x_h = self.stem(img_h)
        else:
            x_h = self.conv1(img_h)
            x_h = self.norm1(x_h)
            x_h = self.relu(x_h)
        x_h = self.maxpool(x_h)
        outs = []
        for i, layer_name in enumerate(self.res_layers):
            res_layer = getattr(self, layer_name)
            x_h = res_layer(x_h)
            if i in self.out_indices:
                outs.append(x_h)

        align_loss = None
        if is_train_like and clean_img is not None:
            # online compute alignment loss
            align_loss = self.compute_align_loss(outs, clean_img)

        return tuple(outs), align_loss

    def train(self, mode=True):
        """Convert the model into training mode while keep normalization layer
        freezed."""
        super(ResNet_ST, self).train(mode)
        self._freeze_stages()
        # ensure vlm stays eval
        self.vlm.eval()
        if mode and self.norm_eval:
            for m in self.modules():
                if isinstance(m, _BatchNorm):
                    m.eval()


@MODELS.register_module()
class ResNet_ST_MultiAlign(BaseModule):
    """
    ResNet backbone + online DINOv2 intermediate-feature alignment (C2-C4 <-> VLM shallow/mid layers).
    前景分支（FG_Net）已移除（按你的要求）。
    """

    arch_settings = {
        18: (BasicBlock, (2, 2, 2, 2)),
        34: (BasicBlock, (3, 4, 6, 3)),
        50: (Bottleneck, (3, 4, 6, 3)),
        101: (Bottleneck, (3, 4, 23, 3)),
        152: (Bottleneck, (3, 8, 36, 3))
    }

    def __init__(self,
                 depth,
                 in_channels=3,
                 stem_channels=None,
                 base_channels=64,
                 # VLM / alignment args
                 vlm_name="facebook/dinov2-with-registers-large",  # 可改为 facebook/dinov2-large 等 HF 名称
                 align_loss_weight=1.0,
                 align_layer_weights=None,  # e.g. [0.8,1.5,1.5] for C2,C3,C4
                 align_target_layers=[25],   # override auto layer selection
                 align_dim_map='vlm',        # 'vlm' means map backbone -> vlm_hidden_dim
                 num_stages=4,
                 strides=(1, 2, 2, 2),
                 dilations=(1, 1, 1, 1),
                 out_indices=(0, 1, 2, 3),
                 style='pytorch',
                 deep_stem=False,
                 avg_down=False,
                 frozen_stages=-1,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', requires_grad=True),
                 norm_eval=True,
                 dcn=None,
                 stage_with_dcn=(False, False, False, False),
                 plugins=None,
                 with_cp=False,
                 zero_init_residual=True,
                 pretrained=None,
                 init_cfg=None):
        super(ResNet_ST_MultiAlign, self).__init__(init_cfg)
        self.zero_init_residual = zero_init_residual
        if depth not in self.arch_settings:
            raise KeyError(f'invalid depth {depth} for resnet')

        # --------- typical ResNet init (unchanged) ----------
        block_init_cfg = None
        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be specified at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is None:
            if init_cfg is None:
                self.init_cfg = [
                    dict(type='Kaiming', layer='Conv2d'),
                    dict(
                        type='Constant',
                        val=1,
                        layer=['_BatchNorm', 'GroupNorm'])
                ]
                block = self.arch_settings[depth][0]
                if self.zero_init_residual:
                    if block is BasicBlock:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm2'))
                    elif block is Bottleneck:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm3'))
        else:
            raise TypeError('pretrained must be a str or None')

        self.depth = depth
        if stem_channels is None:
            stem_channels = base_channels
        self.stem_channels = stem_channels
        self.base_channels = base_channels
        self.num_stages = num_stages
        assert num_stages >= 1 and num_stages <= 4
        self.strides = strides
        self.dilations = dilations
        assert len(strides) == len(dilations) == num_stages
        self.out_indices = out_indices
        assert max(out_indices) < num_stages
        self.style = style
        self.deep_stem = deep_stem
        self.avg_down = avg_down
        self.frozen_stages = frozen_stages
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.with_cp = with_cp
        self.norm_eval = norm_eval
        self.dcn = dcn
        self.stage_with_dcn = stage_with_dcn
        if dcn is not None:
            assert len(stage_with_dcn) == num_stages
        self.plugins = plugins
        self.block, stage_blocks = self.arch_settings[depth]
        self.stage_blocks = stage_blocks[:num_stages]
        self.inplanes = stem_channels

        self._make_stem_layer(in_channels, stem_channels)

        # build Res layers
        self.res_layers = []
        for i, num_blocks in enumerate(self.stage_blocks):
            stride = strides[i]
            dilation = dilations[i]
            dcn_layer = self.dcn if self.stage_with_dcn[i] else None
            if plugins is not None:
                stage_plugins = self.make_stage_plugins(plugins, i)
            else:
                stage_plugins = None
            planes = base_channels * 2**i
            res_layer = self.make_res_layer(
                block=self.block,
                inplanes=self.inplanes,
                planes=planes,
                num_blocks=num_blocks,
                stride=stride,
                dilation=dilation,
                style=self.style,
                avg_down=self.avg_down,
                with_cp=with_cp,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                dcn=dcn_layer,
                plugins=stage_plugins,
                init_cfg=block_init_cfg)
            self.inplanes = planes * self.block.expansion
            layer_name = f'layer{i + 1}'
            self.add_module(layer_name, res_layer)
            self.res_layers.append(layer_name)

        if self.block is BasicBlock:
            expansion = 1
        else:
            expansion = 4

        self._freeze_stages()

        self.feat_dim = self.block.expansion * base_channels * 2**(
            len(self.stage_blocks) - 1)

        # -----------------------------
        #  Setup DINOv2 (HuggingFace) - frozen
        # -----------------------------
        # load HF Dinov2 backbone (will produce hidden_states)
        # vlm_name examples: "facebook/dinov2-base", "facebook/dinov2-large",
        # "facebook/dinov2-with-registers-large" (choose model you have)
        self.vlm_name = vlm_name
        self.vlm = Dinov2Backbone.from_pretrained(vlm_name)
        # ensure frozen
        for p in self.vlm.parameters():
            p.requires_grad = False
        self.vlm.eval()

        # gather VLM config info
        self.vlm_hidden_dim = getattr(self.vlm.config, "hidden_size", self.vlm.config.hidden_size)
        # patch size (may be None for some configs; fallback to 14/16)
        self.vlm_patch_size = getattr(self.vlm.config, "patch_size", getattr(self.vlm.config, "patch_size", 14))
        # expected image size: try config.image_size, else use 518 as reasonable default
        self.vlm_img_size = getattr(self.vlm.config, "image_size", getattr(self.vlm.config, "image_size", 518))
        # number of transformer layers
        self.vlm_num_layers = getattr(self.vlm.config, "num_hidden_layers", getattr(self.vlm.config, "num_hidden_layers", None))
        if self.vlm_num_layers is None:
            # try other names
            self.vlm_num_layers = getattr(self.vlm.config, "num_hidden_layers", None)

        # -----------------------------
        #  Determine which VLM layers to use (shallow/mid1/mid2)
        # -----------------------------
        # if align_target_layers is None:
        #     # choose 3 layers by quantiles of transformer depth
        #     L = self.vlm_num_layers
        #     assert L is not None, "Cannot determine VLM num layers from config."
        #     # idx_shallow = max(0, int(L * 0.2))    # e.g., ~ layer 2 for L=12
        #     # idx_mid1 = max(0, int(L * 0.45))
        #     # idx_mid2 = max(0, int(L * 0.7))
        #     idx_last = max(0, L)
        #     # hidden_states typically has embeddings for each layer; hidden_states[0] is embeddings after embedding layer,
        #     # and hidden_states[i] corresponds to layer i (1..L)
        #     # We'll pick these indices (they index into hidden_states, which includes embeddings)
        #     self.vlm_layer_indices = [idx_last]
        # else:
        #     self.vlm_layer_indices = align_target_layers

        if align_target_layers is None:
            L = self.vlm_num_layers
            self.vlm_layer_indices = [
                max(1, int(L * 0.25)),
                max(1, int(L * 0.50)),
                max(1, int(L * 0.90)),
            ]
        else:
            self.vlm_layer_indices = align_target_layers

        # # backbone 多尺度融合 - 将 C3,C4,C5 统一成 C4 尺度
        # self.fuse_reduce = nn.ModuleList([
        #     nn.Conv2d(self.base_channels * 2 ** (i - 1) * self.block.expansion,
        #               self.base_channels * 16,  # 对齐到 C4 的通道
        #               kernel_size=1)
        #     for i in [1, 2, 3, 4]  # C3,C4,C5
        # ])
        #
        # self.fuse_conv = nn.Sequential(
        #     nn.Conv2d(self.base_channels * 16 * 4, self.base_channels * 16, 3, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(self.base_channels * 16, self.base_channels * 16, 3, padding=1),
        #     nn.ReLU(inplace=True),
        # )
        # -----------------------------
        #  Build backbone->VLM channel mappers for C2,C3,C4
        # -----------------------------
        in_channels_list = [
            base_channels * 2 ** i * expansion for i in range(self.num_stages)
        ]  # typically C2,C3,C4,C5 channels
        self.fog_global_pool = nn.AdaptiveAvgPool2d(1)
        self.fog_global_max_pool = nn.AdaptiveMaxPool2d(1)
        self.fog_mlp = nn.Sequential(
            nn.Linear(in_channels_list[-2], self.vlm_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.vlm_hidden_dim, self.vlm_hidden_dim)
        )
        # We only align C2,C3,C4 -> so take first three out_indices
        # map positions: outs list will correspond to out_indices order; we'll align first 3 of them to vlm layers
        self.align_proj = nn.ModuleList()
        # for i, c in enumerate(in_channels_list[-2]):  # C2,C3,C4
            # 1x1 conv: map c -> vlm_hidden_dim (no spatial down/up)
            # self.align_proj.append(nn.Conv2d(c, self.vlm_hidden_dim, kernel_size=1, bias=False))

        self.align_proj.append(nn.Conv2d(in_channels_list[-2], self.vlm_hidden_dim, kernel_size=1, bias=False))

        # optional bn + act after each mapping
        self.align_bn = nn.ModuleList([nn.BatchNorm2d(self.vlm_hidden_dim) for _ in range(len(self.align_proj))])
        self.align_act = nn.ReLU(inplace=True)

        # loss weights
        self.align_loss_weight = align_loss_weight
        # if align_layer_weights is None:
        #     # set larger weights for middle layers as you requested
        #     # self.align_layer_weights = [0.2, 0.4, 0.4]
        #     self.align_layer_weights = self.align_loss_weight
        # else:
        #     self.align_layer_weights = align_layer_weights

        self._freeze_stages()
        self.feat_dim = self.block.expansion * base_channels * 2**(len(self.stage_blocks) - 1)

    def make_stage_plugins(self, plugins, stage_idx):
        """Make plugins for ResNet ``stage_idx`` th stage.

        Currently we support to insert ``context_block``,
        ``empirical_attention_block``, ``nonlocal_block`` into the backbone
        like ResNet/ResNeXt. They could be inserted after conv1/conv2/conv3 of
        Bottleneck.

        An example of plugins format could be:

        Examples:
            >>> plugins=[
            ...     dict(cfg=dict(type='xxx', arg1='xxx'),
            ...          stages=(False, True, True, True),
            ...          position='after_conv2'),
            ...     dict(cfg=dict(type='yyy'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3'),
            ...     dict(cfg=dict(type='zzz', postfix='1'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3'),
            ...     dict(cfg=dict(type='zzz', postfix='2'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3')
            ... ]
            >>> self = ResNet(depth=18)
            >>> stage_plugins = self.make_stage_plugins(plugins, 0)
            >>> assert len(stage_plugins) == 3

        Suppose ``stage_idx=0``, the structure of blocks in the stage would be:

        .. code-block:: none

            conv1-> conv2->conv3->yyy->zzz1->zzz2

        Suppose 'stage_idx=1', the structure of blocks in the stage would be:

        .. code-block:: none

            conv1-> conv2->xxx->conv3->yyy->zzz1->zzz2

        If stages is missing, the plugin would be applied to all stages.

        Args:
            plugins (list[dict]): List of plugins cfg to build. The postfix is
                required if multiple same type plugins are inserted.
            stage_idx (int): Index of stage to build

        Returns:
            list[dict]: Plugins for current stage
        """
        stage_plugins = []
        for plugin in plugins:
            plugin = plugin.copy()
            stages = plugin.pop('stages', None)
            assert stages is None or len(stages) == self.num_stages
            # whether to insert plugin into current stage
            if stages is None or stages[stage_idx]:
                stage_plugins.append(plugin)

        return stage_plugins

    def make_res_layer(self, **kwargs):
        """Pack all blocks in a stage into a ``ResLayer``."""
        return ResLayer(**kwargs)

    @property
    def norm1(self):
        """nn.Module: the normalization layer named "norm1" """
        return getattr(self, self.norm1_name)

    def _make_stem_layer(self, in_channels, stem_channels):
        if self.deep_stem:
            self.stem = nn.Sequential(
                build_conv_layer(
                    self.conv_cfg,
                    in_channels,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels)[1],
                nn.ReLU(inplace=True))
        else:
            self.conv1 = build_conv_layer(
                self.conv_cfg,
                in_channels,
                stem_channels,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False)
            self.norm1_name, norm1 = build_norm_layer(
                self.norm_cfg, stem_channels, postfix=1)
            self.add_module(self.norm1_name, norm1)
            self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            if self.deep_stem:
                self.stem.eval()
                for param in self.stem.parameters():
                    param.requires_grad = False
            else:
                self.norm1.eval()
                for m in [self.conv1, self.norm1]:
                    for param in m.parameters():
                        param.requires_grad = False

        for i in range(1, self.frozen_stages + 1):
            m = getattr(self, f'layer{i}')
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

    def _preprocess_clean_for_vlm(self, clean_img):
        """
        clean_img: tensor [B,3,H,W], float in [0,1] (typical)
        Returns: pixel_values (B,3,vlm_img_size,vlm_img_size), normalized to VLM mean/std
        We do simple resize + normalize (same mean/std as ImageNet)
        """
        device = clean_img.device
        B = clean_img.shape[0]
        # resize to (vlm_img_size, vlm_img_size)
        if clean_img.shape[2] != self.vlm_img_size or clean_img.shape[3] != self.vlm_img_size:
            x = F.interpolate(clean_img, size=(self.vlm_img_size, self.vlm_img_size), mode='bilinear', align_corners=False)
        else:
            x = clean_img
        # assume input in [0,1]; normalize
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1,3,1,1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1,3,1,1)
        x = (x - mean) / std
        return x

    def _vlm_hidden_tokens_to_map(self, hidden_states_layer):
        """
        hidden_states_layer: Tensor [B, seq_len, D] including CLS token at pos 0 in most HF implementations.
        Returns: feature map [B, D, Hpatch, Wpatch] (no pooling, raw patch tokens).
        """
        # assume hidden_states_layer shape [B, seq_len, D]
        B, seq_len, D = hidden_states_layer.shape
        # exclude cls token if present (commonly at index 0)
        # heuristic: if seq_len is (img_size/patch_size)^2 + 1, then cls present.
        # compute expected patches for configured image size
        p = self.vlm_patch_size
        Hp = self.vlm_img_size // p
        Wp = Hp
        expected_patches = Hp * Wp
        if seq_len == expected_patches + 1:
            # tokens = hidden_states_layer[:, 1:, :]  # [B, P, D]
            cls_tokens = hidden_states_layer[:, 0, :]
        # elif seq_len == expected_patches:
        #     tokens = hidden_states_layer
        # else:
        #     # fallback: try to infer sqrt
        #     P = seq_len - 1 if seq_len > 1 else seq_len
        #     s = int(math.sqrt(P))
        #     if s * s == P:
        #         tokens = hidden_states_layer[:, -P:, :]
        #         Hp = Wp = s
        #     else:
        #         # last resort: reshape by nearest square
        #         s = int(math.sqrt(seq_len))
        #         tokens = hidden_states_layer[:, :s * s, :]
        #         Hp = Wp = s
        #
        # # reshape to [B, D, Hp, Wp]
        # B, P, D = tokens.shape
        # s = int(math.sqrt(P))
        # tokens = tokens[:, :s*s, :]  # ensure square
        # tokens_map = tokens.transpose(1, 2).reshape(B, D, s, s)  # [B, D, s, s]
        return cls_tokens

    def _vlm_hidden_get_cls(self, hidden_states_layer):
        """
        hidden_states_layer: [B, seq_len, D]
        返回 CLS token [B, D]
        """
        return hidden_states_layer[:, 0, :]
    # def compute_align_loss(self, backbone_outs, clean_img):
    #     """
    #     backbone_outs: tuple/list of backbone features (in out_indices order).
    #                    we expect at least 3 levels (we use first 3: C2,C3,C4)
    #                    each is [B,Ck,Hk,Wk]
    #     clean_img: Tensor [B,3,H,W] (raw clean image in 0-1 floats)
    #     Returns: scalar align loss
    #     """
    #     device = clean_img.device
    #     # B = clean_img.shape[0]
    #
    #     # 1) preprocess and forward through VLM -> get hidden_states
    #     pixel_values = self._preprocess_clean_for_vlm(clean_img)  # [B,3,vlm_img_size,vlm_img_size]
    #     # pass through vlm (outputs include hidden_states if model configured)
    #     with torch.no_grad():
    #         # ensure model returns hidden_states
    #         out = self.vlm(pixel_values=pixel_values, output_hidden_states=True)
    #         hidden_states = out.hidden_states  # tuple: len L+1, each [B, seq_len, D]
    #     # 2) extract chosen layers' token maps
    #     vlm_maps = []
    #     for li in self.vlm_layer_indices:
    #         # index into hidden_states (embedding or each layer). Hidden states can be (embedding, layer1, layer2,...)
    #         # ensure index within range
    #         idx = min(max(li, 0), len(hidden_states)-1)
    #         h = hidden_states[idx]  # [B, seq_len, D]
    #         # convert to map [B, D, Hp, Wp]
    #         tokens_map = self._vlm_hidden_tokens_to_map(h)  # [B, D, Hp, Wp]
    #         vlm_maps.append(tokens_map.to(device))
    #
    #     # 3) for each of first 3 backbone_outs (C2,C3,C4), map backbone channels -> vlm_hidden_dim and compute loss
    #     losses = []
    #     for i in range(min(1, len(backbone_outs))):
    #         fh = backbone_outs[-2]  # [B, Ck, Hk, Wk]
    #         proj = self.align_proj[i]
    #         bn = self.align_bn[i]
    #         # map to vlm dim
    #         z = proj(fh)           # [B, D, Hk, Wk]
    #         z = bn(z)
    #         z = self.align_act(z)
    #         # normalize per-channel vector
    #         # get corresponding vlm_map
    #         vlm_map = vlm_maps[i]  # [B, D, Hp, Wp]
    #         # interpolate vlm_map -> (Hk, Wk)
    #         # vlm_resized = F.interpolate(vlm_map, size=z.shape[-2:], mode='bilinear', align_corners=False)
    #         z_resized = F.interpolate(z, size=vlm_map.shape[-2:], mode='bilinear', align_corners=False)
    #         # now z and vlm_resized have shape [B, D, Hk, Wk]
    #         # compute cosine similarity per position
    #         # normalize along channel dim
    #         z_n = F.normalize(z_resized, dim=1)             # [B, D, H, W]
    #         v_n = F.normalize(vlm_map, dim=1)   # [B, D, H, W]
    #         # pointwise dot and mean
    #         cos = (z_n * v_n).sum(dim=1)            # [B, H, W] cosine values in [-1,1]
    #         loss_i = torch.mean(1.0 - cos)          # scalar
    #         losses.append(loss_i)
    #
    #     if len(losses) == 0:
    #         return torch.tensor(0., device=device)
    #     align_loss = torch.stack(losses).sum() * self.align_loss_weight
    #     return align_loss

    def compute_align_loss(self,
                           backbone_outs,
                           clean_img,
                           stored_alignmap_clean=None,
                           stored_alignmap_fog=None):
        """
        backbone_outs: your backbone normalized features list [C1, C2, C3, C4, C5]
        vlm_outputs: output from DINOv2-with-registers-large
        """

        pixel_values = self._preprocess_clean_for_vlm(clean_img)  # [B,3,vlm_img_size,vlm_img_size]
        # pass through vlm (outputs include hidden_states if model configured)
        with torch.no_grad():
            # ensure model returns hidden_states
            vlm_outputs = self.vlm(pixel_values=pixel_values, output_hidden_states=True)
        # ----------- 1. Clean 图像的 CLS token -----------
        last_hidden_layer_idx = -1
        layer_hidden_states = vlm_outputs.hidden_states[last_hidden_layer_idx]
        vlm_cls = self._vlm_hidden_tokens_to_map(layer_hidden_states)  # [B, D]
        vlm_cls = F.normalize(vlm_cls, dim=1)  # 归一化

        # ----------- 2. Fog 图像 backbone 的 C5 特征 -----------
        fh = backbone_outs[-2]  # C5: [B, C5, H, W]

        # global pooling → [B, C5]
        fog_vec_avg = self.fog_global_pool(fh).flatten(1)
        fog_vec_max = self.fog_global_max_pool(fh).flatten(1)

        pooled_fog_vec = fog_vec_max + fog_vec_avg

        # MLP → [B, D]
        fog_vec = self.fog_mlp(pooled_fog_vec)

        pooled_proj = F.linear(
            pooled_fog_vec,
            torch.eye(self.vlm_hidden_dim, device=pooled_fog_vec.device, dtype=pooled_fog_vec.dtype)[:,
            :pooled_fog_vec.shape[1]]
        ) if pooled_fog_vec.shape[1] != self.vlm_hidden_dim else pooled_fog_vec

        fog_vec = fog_vec + pooled_proj

        fog_vec = F.normalize(fog_vec, dim=1)

        # ----------- 3. Cosine loss 对齐 -----------
        cos_sim = (fog_vec * vlm_cls).sum(dim=1)  # [B]
        loss = (1 - cos_sim).mean() * self.align_loss_weight

        # ----------- 4. 存储用于 visualization（可选）-----------
        if stored_alignmap_clean is not None:
            stored_alignmap_clean.append(vlm_cls.detach().cpu())
            stored_alignmap_fog.append(fog_vec.detach().cpu())

        return loss

    # def compute_align_loss(self,
    #                        backbone_outs,
    #                        clean_img,
    #                        stored_alignmap_clean=None,
    #                        stored_alignmap_fog=None):
    #     """
    #     backbone_outs: C2,C3,C4,C5
    #     """
    #
    #     # ------------------------------
    #     # 1. Clean → DINOv2 CLS tokens
    #     # ------------------------------
    #     pixel_values = self._preprocess_clean_for_vlm(clean_img)
    #     with torch.no_grad():
    #         vlm_outputs = self.vlm(pixel_values=pixel_values, output_hidden_states=True)
    #         hidden_states = vlm_outputs.hidden_states  # list of all layers
    #
    #     vlm_cls_list = []
    #     for li in self.vlm_layer_indices:
    #         idx = min(max(li, 0), len(hidden_states) - 1)
    #         cls = self._vlm_hidden_get_cls(hidden_states[idx])  # [B, D]
    #         vlm_cls_list.append(cls)
    #
    #     # 多层 CLS 聚合（简单平均，你可以换 attention）
    #     vlm_cls = torch.stack(vlm_cls_list, dim=1).mean(dim=1)
    #     vlm_cls = F.normalize(vlm_cls, dim=1)
    #
    #     # ------------------------------
    #     # 2. Backbone 多尺度融合 C3 + C4 + C5
    #     # ------------------------------
    #     C2, C3, C4, C5 = backbone_outs[-4], backbone_outs[-3], backbone_outs[-2], backbone_outs[-1]
    #
    #     # Reduce 通道
    #     rs = []
    #     for feat, conv in zip([C2, C3, C4, C5], self.fuse_reduce):
    #         rs.append(conv(feat))
    #
    #     # resize 到 C4 spatial size
    #     H, W = C4.shape[2], C4.shape[3]
    #     rs = [F.interpolate(r, size=(H, W), mode="bilinear", align_corners=False) for r in rs]
    #
    #     fused = torch.cat(rs, dim=1)  # [B, 3*C4_channels, H, W]
    #     fused = self.fuse_conv(fused)  # [B, C4_channels, H, W]
    #
    #     # ------------------------------
    #     # 3. Pooling → Vec
    #     # ------------------------------
    #     v_avg = F.adaptive_avg_pool2d(fused, 1).flatten(1)
    #     v_max = F.adaptive_max_pool2d(fused, 1).flatten(1)
    #     fog_vec = v_avg + v_max
    #
    #     # MLP +  residual（投影）
    #     proj = self.fog_mlp(fog_vec)
    #     if proj.shape[1] == fog_vec.shape[1]:
    #         fog_vec = proj + fog_vec
    #     else:
    #         fog_vec = proj
    #
    #     fog_vec = F.normalize(fog_vec, dim=1)
    #
    #     # ------------------------------
    #     # 4. Cosine 对齐损失
    #     # ------------------------------
    #     cos_sim = (fog_vec * vlm_cls).sum(dim=1)
    #     loss = (1 - cos_sim).mean() * self.align_loss_weight
    #
    #     # ------------------------------
    #     # 5. 可选可视化
    #     # ------------------------------
    #     if stored_alignmap_clean is not None:
    #         stored_alignmap_clean.append(vlm_cls.detach().cpu())
    #         stored_alignmap_fog.append(fog_vec.detach().cpu())
    #
    #     return loss

    def forward(self, x):
        """
        x: either Tensor [B,3,H,W] in test, or a custom container in train:
           we follow your previous convention: if x.dim()==5 or x is tuple/list:
           - x[0] : fog image tensor [B,3,H,W]
           - x[1] : (optionally) placeholder, ignored (previously mask)
           - x[2] : clean image tensor [B,3,H,W]  <-- used to extract VLM features online
        Returns:
           tuple(outs...), align_loss (or None)
        """
        # support both patterns: if input is tuple/list or 5D tensor
        is_train_like = isinstance(x, (list, tuple)) or x.dim() > 4

        if is_train_like:
            img_h = x[0]  # fog image
            clean_img = x[1]
        else:
            img_h = x

        # backbone forward (standard)
        if self.deep_stem:
            x_h = self.stem(img_h)
        else:
            x_h = self.conv1(img_h)
            x_h = self.norm1(x_h)
            x_h = self.relu(x_h)
        x_h = self.maxpool(x_h)
        outs = []
        for i, layer_name in enumerate(self.res_layers):
            res_layer = getattr(self, layer_name)
            x_h = res_layer(x_h)
            if i in self.out_indices:
                outs.append(x_h)

        align_loss = None
        if is_train_like and clean_img is not None:
            # online compute alignment loss
            align_loss = self.compute_align_loss(outs, clean_img)

        return tuple(outs), align_loss

    def train(self, mode=True):
        """Convert the model into training mode while keep normalization layer
        freezed."""
        super(ResNet_ST_MultiAlign, self).train(mode)
        self._freeze_stages()
        # ensure vlm stays eval
        self.vlm.eval()
        if mode and self.norm_eval:
            for m in self.modules():
                if isinstance(m, _BatchNorm):
                    m.eval()

@MODELS.register_module()
class ResNet_FGST(BaseModule):
    """ResNet backbone with foreground prediction.

    Args:
        depth (int): Depth of resnet, from {18, 34, 50, 101, 152}.
        stem_channels (int | None): Number of stem channels. If not specified,
            it will be the same as `base_channels`. Default: None.
        base_channels (int): Number of base channels of res layer. Default: 64.
        in_channels (int): Number of input image channels. Default: 3.
        num_stages (int): Resnet stages. Default: 4.
        strides (Sequence[int]): Strides of the first block of each stage.
        dilations (Sequence[int]): Dilation of each stage.
        out_indices (Sequence[int]): Output from which stages.
        style (str): `pytorch` or `caffe`. If set to "pytorch", the stride-two
            layer is the 3x3 conv layer, otherwise the stride-two layer is
            the first 1x1 conv layer.
        deep_stem (bool): Replace 7x7 conv in input stem with 3 3x3 conv
        avg_down (bool): Use AvgPool instead of stride conv when
            downsampling in the bottleneck.
        frozen_stages (int): Stages to be frozen (stop grad and set eval mode).
            -1 means not freezing any parameters.
        norm_cfg (dict): Dictionary to construct and config norm layer.
        norm_eval (bool): Whether to set norm layers to eval mode, namely,
            freeze running stats (mean and var). Note: Effect on Batch Norm
            and its variants only.
        plugins (list[dict]): List of plugins for stages, each dict contains:

            - cfg (dict, required): Cfg dict to build plugin.
            - position (str, required): Position inside block to insert
              plugin, options are 'after_conv1', 'after_conv2', 'after_conv3'.
            - stages (tuple[bool], optional): Stages to apply plugin, length
              should be same as 'num_stages'.
        with_cp (bool): Use checkpoint or not. Using checkpoint will save some
            memory while slowing down the training speed.
        zero_init_residual (bool): Whether to use zero init for last norm layer
            in resblocks to let them behave as identity.
        pretrained (str, optional): model pretrained path. Default: None
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None

    Example:
        >>> from mmdet.models import ResNet
        >>> import torch
        >>> self = ResNet(depth=18)
        >>> self.eval()
        >>> inputs = torch.rand(1, 3, 32, 32)
        >>> level_outputs = self.forward(inputs)
        >>> for level_out in level_outputs:
        ...     print(tuple(level_out.shape))
        (1, 64, 8, 8)
        (1, 128, 4, 4)
        (1, 256, 2, 2)
        (1, 512, 1, 1)
    """

    arch_settings = {
        18: (BasicBlock, (2, 2, 2, 2)),
        34: (BasicBlock, (3, 4, 6, 3)),
        50: (Bottleneck, (3, 4, 6, 3)),
        101: (Bottleneck, (3, 4, 23, 3)),
        152: (Bottleneck, (3, 8, 36, 3))
    }

    def __init__(self,
                 depth,
                 in_channels=3,
                 stem_channels=None,
                 base_channels=64,
                 vlm_name="facebook/dinov2-with-registers-large",  # 可改为 facebook/dinov2-large 等 HF 名称
                 align_loss_weight=0.1,
                 align_layer_weights=None,  # e.g. [0.8,1.5,1.5] for C2,C3,C4
                 align_target_layers=None,
                 bce_loss_weight=1,
                 num_stages=4,
                 strides=(1, 2, 2, 2),
                 dilations=(1, 1, 1, 1),
                 out_indices=(0, 1, 2, 3),
                 style='pytorch',
                 deep_stem=False,
                 avg_down=False,
                 frozen_stages=-1,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', requires_grad=True),
                 norm_eval=True,
                 dcn=None,
                 stage_with_dcn=(False, False, False, False),
                 plugins=None,
                 with_cp=False,
                 zero_init_residual=True,
                 pretrained=None,
                 init_cfg=None):
        super(ResNet_FGST, self).__init__(init_cfg)
        self.bce_loss_weight = bce_loss_weight
        self.zero_init_residual = zero_init_residual
        if depth not in self.arch_settings:
            raise KeyError(f'invalid depth {depth} for resnet')

        block_init_cfg = None
        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be specified at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is None:
            if init_cfg is None:
                self.init_cfg = [
                    dict(type='Kaiming', layer='Conv2d'),
                    dict(
                        type='Constant',
                        val=1,
                        layer=['_BatchNorm', 'GroupNorm'])
                ]
                block = self.arch_settings[depth][0]
                if self.zero_init_residual:
                    if block is BasicBlock:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm2'))
                    elif block is Bottleneck:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm3'))
        else:
            raise TypeError('pretrained must be a str or None')

        self.depth = depth
        if stem_channels is None:
            stem_channels = base_channels
        self.stem_channels = stem_channels
        self.base_channels = base_channels
        self.num_stages = num_stages
        assert num_stages >= 1 and num_stages <= 4
        self.strides = strides
        self.dilations = dilations
        assert len(strides) == len(dilations) == num_stages
        self.out_indices = out_indices
        assert max(out_indices) < num_stages
        self.style = style
        self.deep_stem = deep_stem
        self.avg_down = avg_down
        self.frozen_stages = frozen_stages
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.with_cp = with_cp
        self.norm_eval = norm_eval
        self.dcn = dcn
        self.stage_with_dcn = stage_with_dcn
        if dcn is not None:
            assert len(stage_with_dcn) == num_stages
        self.plugins = plugins
        self.block, stage_blocks = self.arch_settings[depth]
        self.stage_blocks = stage_blocks[:num_stages]
        self.inplanes = stem_channels

        self._make_stem_layer(in_channels, stem_channels)

        self.res_layers = []
        for i, num_blocks in enumerate(self.stage_blocks):
            stride = strides[i]
            dilation = dilations[i]
            dcn = self.dcn if self.stage_with_dcn[i] else None
            if plugins is not None:
                stage_plugins = self.make_stage_plugins(plugins, i)
            else:
                stage_plugins = None
            planes = base_channels * 2**i
            res_layer = self.make_res_layer(
                block=self.block,
                inplanes=self.inplanes,
                planes=planes,
                num_blocks=num_blocks,
                stride=stride,
                dilation=dilation,
                style=self.style,
                avg_down=self.avg_down,
                with_cp=with_cp,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                dcn=dcn,
                plugins=stage_plugins,
                init_cfg=block_init_cfg)
            self.inplanes = planes * self.block.expansion
            layer_name = f'layer{i + 1}'
            self.add_module(layer_name, res_layer)
            self.res_layers.append(layer_name)

        if self.block is BasicBlock:
            expansion = 1
        else:
            expansion = 4

        # -----------------------------
        #  Setup DINOv2 (HuggingFace) - frozen
        # -----------------------------
        # load HF Dinov2 backbone (will produce hidden_states)
        # vlm_name examples: "facebook/dinov2-base", "facebook/dinov2-large",
        # "facebook/dinov2-with-registers-large" (choose model you have)
        self.vlm_name = vlm_name
        self.vlm = Dinov2Backbone.from_pretrained(vlm_name)
        # ensure frozen
        for p in self.vlm.parameters():
            p.requires_grad = False
        self.vlm.eval()

        # gather VLM config info
        self.vlm_hidden_dim = getattr(self.vlm.config, "hidden_size", self.vlm.config.hidden_size)
        # patch size (may be None for some configs; fallback to 14/16)
        self.vlm_patch_size = getattr(self.vlm.config, "patch_size", getattr(self.vlm.config, "patch_size", 14))
        # expected image size: try config.image_size, else use 518 as reasonable default
        self.vlm_img_size = getattr(self.vlm.config, "image_size", getattr(self.vlm.config, "image_size", 518))
        # number of transformer layers
        self.vlm_num_layers = getattr(self.vlm.config, "num_hidden_layers", getattr(self.vlm.config, "num_hidden_layers", None))
        if self.vlm_num_layers is None:
            # try other names
            self.vlm_num_layers = getattr(self.vlm.config, "num_hidden_layers", None)

        # -----------------------------
        #  Determine which VLM layers to use (shallow/mid1/mid2)
        # -----------------------------
        if align_target_layers is None:
            # choose 3 layers by quantiles of transformer depth
            L = self.vlm_num_layers
            assert L is not None, "Cannot determine VLM num layers from config."
            # idx_shallow = max(0, int(L * 0.2))    # e.g., ~ layer 2 for L=12
            # idx_mid1 = max(0, int(L * 0.45))
            # idx_mid2 = max(0, int(L * 0.7))
            idx_last = max(0, L)
            # hidden_states typically has embeddings for each layer; hidden_states[0] is embeddings after embedding layer,
            # and hidden_states[i] corresponds to layer i (1..L)
            # We'll pick these indices (they index into hidden_states, which includes embeddings)
            self.vlm_layer_indices = [idx_last]
        else:
            self.vlm_layer_indices = align_target_layers

        # -----------------------------
        #  Build backbone->VLM channel mappers for C2,C3,C4
        # -----------------------------
        in_channels_list = [
            base_channels * 2 ** i * expansion for i in range(self.num_stages)
        ]  # typically C2,C3,C4,C5 channels
        self.fog_global_pool = nn.AdaptiveAvgPool2d(1)
        self.fog_global_max_pool = nn.AdaptiveMaxPool2d(1)
        self.fog_mlp = nn.Sequential(
            nn.Linear(in_channels_list[-2], self.vlm_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.vlm_hidden_dim, self.vlm_hidden_dim)
        )
        # We only align C2,C3,C4 -> so take first three out_indices
        # map positions: outs list will correspond to out_indices order; we'll align first 3 of them to vlm layers
        # self.align_proj = nn.ModuleList()
        # # for i, c in enumerate(in_channels_list[-2]):  # C2,C3,C4
        #     # 1x1 conv: map c -> vlm_hidden_dim (no spatial down/up)
        #     # self.align_proj.append(nn.Conv2d(c, self.vlm_hidden_dim, kernel_size=1, bias=False))
        #
        # self.align_proj.append(nn.Conv2d(in_channels_list[-1], self.vlm_hidden_dim, kernel_size=1, bias=False))
        #
        # # optional bn + act after each mapping
        # self.align_bn = nn.ModuleList([nn.BatchNorm2d(self.vlm_hidden_dim) for _ in range(len(self.align_proj))])
        # self.align_act = nn.ReLU(inplace=True)

        # loss weights
        self.align_loss_weight = align_loss_weight
        # if align_layer_weights is None:
        #     # set larger weights for middle layers as you requested
        #     # self.align_layer_weights = [0.2, 0.4, 0.4]
        #     self.align_layer_weights = self.align_loss_weight
        # else:
        #     self.align_layer_weights = align_layer_weights

        in_channels_list = [
            base_channels * 2 ** i * expansion for i in range(self.num_stages)
        ]
        self.fg_net = FG_Net(in_channels_list=in_channels_list, mid_channels=128)

        # === 前景掩码损失 ===
        self.mask_loss_fn = nn.BCEWithLogitsLoss()

        self._freeze_stages()

        self.feat_dim = self.block.expansion * base_channels * 2**(
            len(self.stage_blocks) - 1)

    def make_stage_plugins(self, plugins, stage_idx):
        """Make plugins for ResNet ``stage_idx`` th stage.

        Currently we support to insert ``context_block``,
        ``empirical_attention_block``, ``nonlocal_block`` into the backbone
        like ResNet/ResNeXt. They could be inserted after conv1/conv2/conv3 of
        Bottleneck.

        An example of plugins format could be:

        Examples:
            >>> plugins=[
            ...     dict(cfg=dict(type='xxx', arg1='xxx'),
            ...          stages=(False, True, True, True),
            ...          position='after_conv2'),
            ...     dict(cfg=dict(type='yyy'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3'),
            ...     dict(cfg=dict(type='zzz', postfix='1'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3'),
            ...     dict(cfg=dict(type='zzz', postfix='2'),
            ...          stages=(True, True, True, True),
            ...          position='after_conv3')
            ... ]
            >>> self = ResNet(depth=18)
            >>> stage_plugins = self.make_stage_plugins(plugins, 0)
            >>> assert len(stage_plugins) == 3

        Suppose ``stage_idx=0``, the structure of blocks in the stage would be:

        .. code-block:: none

            conv1-> conv2->conv3->yyy->zzz1->zzz2

        Suppose 'stage_idx=1', the structure of blocks in the stage would be:

        .. code-block:: none

            conv1-> conv2->xxx->conv3->yyy->zzz1->zzz2

        If stages is missing, the plugin would be applied to all stages.

        Args:
            plugins (list[dict]): List of plugins cfg to build. The postfix is
                required if multiple same type plugins are inserted.
            stage_idx (int): Index of stage to build

        Returns:
            list[dict]: Plugins for current stage
        """
        stage_plugins = []
        for plugin in plugins:
            plugin = plugin.copy()
            stages = plugin.pop('stages', None)
            assert stages is None or len(stages) == self.num_stages
            # whether to insert plugin into current stage
            if stages is None or stages[stage_idx]:
                stage_plugins.append(plugin)

        return stage_plugins

    def make_res_layer(self, **kwargs):
        """Pack all blocks in a stage into a ``ResLayer``."""
        return ResLayer(**kwargs)

    @property
    def norm1(self):
        """nn.Module: the normalization layer named "norm1" """
        return getattr(self, self.norm1_name)

    def _make_stem_layer(self, in_channels, stem_channels):
        if self.deep_stem:
            self.stem = nn.Sequential(
                build_conv_layer(
                    self.conv_cfg,
                    in_channels,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels)[1],
                nn.ReLU(inplace=True))
        else:
            self.conv1 = build_conv_layer(
                self.conv_cfg,
                in_channels,
                stem_channels,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False)
            self.norm1_name, norm1 = build_norm_layer(
                self.norm_cfg, stem_channels, postfix=1)
            self.add_module(self.norm1_name, norm1)
            self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            if self.deep_stem:
                self.stem.eval()
                for param in self.stem.parameters():
                    param.requires_grad = False
            else:
                self.norm1.eval()
                for m in [self.conv1, self.norm1]:
                    for param in m.parameters():
                        param.requires_grad = False

        for i in range(1, self.frozen_stages + 1):
            m = getattr(self, f'layer{i}')
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

    def _preprocess_clean_for_vlm(self, clean_img):
        """
        clean_img: tensor [B,3,H,W], float in [0,1] (typical)
        Returns: pixel_values (B,3,vlm_img_size,vlm_img_size), normalized to VLM mean/std
        We do simple resize + normalize (same mean/std as ImageNet)
        """
        device = clean_img.device
        B = clean_img.shape[0]
        # resize to (vlm_img_size, vlm_img_size)
        if clean_img.shape[2] != self.vlm_img_size or clean_img.shape[3] != self.vlm_img_size:
            x = F.interpolate(clean_img, size=(self.vlm_img_size, self.vlm_img_size), mode='bilinear', align_corners=False)
        else:
            x = clean_img
        # assume input in [0,1]; normalize
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1,3,1,1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1,3,1,1)
        x = (x - mean) / std
        return x

    def _vlm_hidden_tokens_to_map(self, hidden_states_layer):
        """
        hidden_states_layer: Tensor [B, seq_len, D] including CLS token at pos 0 in most HF implementations.
        Returns: feature map [B, D, Hpatch, Wpatch] (no pooling, raw patch tokens).
        """
        # assume hidden_states_layer shape [B, seq_len, D]
        B, seq_len, D = hidden_states_layer.shape
        # exclude cls token if present (commonly at index 0)
        # heuristic: if seq_len is (img_size/patch_size)^2 + 1, then cls present.
        # compute expected patches for configured image size
        p = self.vlm_patch_size
        Hp = self.vlm_img_size // p
        Wp = Hp
        expected_patches = Hp * Wp
        if seq_len == expected_patches + 1:
            # tokens = hidden_states_layer[:, 1:, :]  # [B, P, D]
            cls_tokens = hidden_states_layer[:, 0, :]
        # elif seq_len == expected_patches:
        #     tokens = hidden_states_layer
        # else:
        #     # fallback: try to infer sqrt
        #     P = seq_len - 1 if seq_len > 1 else seq_len
        #     s = int(math.sqrt(P))
        #     if s * s == P:
        #         tokens = hidden_states_layer[:, -P:, :]
        #         Hp = Wp = s
        #     else:
        #         # last resort: reshape by nearest square
        #         s = int(math.sqrt(seq_len))
        #         tokens = hidden_states_layer[:, :s * s, :]
        #         Hp = Wp = s
        #
        # # reshape to [B, D, Hp, Wp]
        # B, P, D = tokens.shape
        # s = int(math.sqrt(P))
        # tokens = tokens[:, :s*s, :]  # ensure square
        # tokens_map = tokens.transpose(1, 2).reshape(B, D, s, s)  # [B, D, s, s]
        return cls_tokens

    def compute_align_loss(self,
                           backbone_outs,
                           clean_img,
                           stored_alignmap_clean=None,
                           stored_alignmap_fog=None):
        """
        backbone_outs: your backbone normalized features list [C1, C2, C3, C4, C5]
        vlm_outputs: output from DINOv2-with-registers-large
        """

        pixel_values = self._preprocess_clean_for_vlm(clean_img)  # [B,3,vlm_img_size,vlm_img_size]
        # pass through vlm (outputs include hidden_states if model configured)
        with torch.no_grad():
            # ensure model returns hidden_states
            vlm_outputs = self.vlm(pixel_values=pixel_values, output_hidden_states=True)
        # ----------- 1. Clean 图像的 CLS token -----------
        last_hidden_layer_idx = -1
        layer_hidden_states = vlm_outputs.hidden_states[last_hidden_layer_idx]
        vlm_cls = self._vlm_hidden_tokens_to_map(layer_hidden_states)  # [B, D]
        vlm_cls = F.normalize(vlm_cls, dim=1)  # 归一化

        # ----------- 2. Fog 图像 backbone 的 C5 特征 -----------
        fh = backbone_outs[-2]  # C5: [B, C5, H, W]

        # global pooling → [B, C5]
        fog_vec_avg = self.fog_global_pool(fh).flatten(1)
        fog_vec_max = self.fog_global_max_pool(fh).flatten(1)

        pooled_fog_vec = fog_vec_max + fog_vec_avg

        # MLP → [B, D]
        fog_vec = self.fog_mlp(pooled_fog_vec)

        pooled_proj = F.linear(
            pooled_fog_vec,
            torch.eye(self.vlm_hidden_dim, device=pooled_fog_vec.device, dtype=pooled_fog_vec.dtype)[:,
            :pooled_fog_vec.shape[1]]
        ) if pooled_fog_vec.shape[1] != self.vlm_hidden_dim else pooled_fog_vec

        fog_vec = fog_vec + pooled_proj

        fog_vec = F.normalize(fog_vec, dim=1)

        # ----------- 3. Cosine loss 对齐 -----------
        cos_sim = (fog_vec * vlm_cls).sum(dim=1)  # [B]
        loss = (1 - cos_sim).mean() * self.align_loss_weight

        # ----------- 4. 存储用于 visualization（可选）-----------
        if stored_alignmap_clean is not None:
            stored_alignmap_clean.append(vlm_cls.detach().cpu())
            stored_alignmap_fog.append(fog_vec.detach().cpu())

        return loss

    def forward(self, x):
        """Forward function."""
        is_train_like = isinstance(x, (list, tuple)) or x.dim() > 4

        if is_train_like:
            img_h = x[0]  # fog image
            clean_img = x[1]
            fg_mask_gt = x[2].mean(dim=1, keepdim=True) / 255
        else:
            img_h = x

        # backbone forward (standard)
        if self.deep_stem:
            x_h = self.stem(img_h)
        else:
            x_h = self.conv1(img_h)
            x_h = self.norm1(x_h)
            x_h = self.relu(x_h)
        x_h = self.maxpool(x_h)
        outs = []
        for i, layer_name in enumerate(self.res_layers):
            res_layer = getattr(self, layer_name)
            x_h = res_layer(x_h)
            if i in self.out_indices:
                outs.append(x_h)


        align_loss = None
        mask_loss = None
        if is_train_like and clean_img is not None:
            # online compute alignment loss
            align_loss = self.compute_align_loss(outs, clean_img)

            # === 计算前景预测结果 ===
            pred_mask = self.fg_net(outs)

            # === 训练阶段计算损失 ===
            #     fg_mask_gt = F.interpolate(fg_mask_gt, size=pred_mask.shape[-2:], mode='bilinear', align_corners=False)
            pred_mask = F.interpolate(pred_mask, size=fg_mask_gt.shape[-2:], mode='bilinear', align_corners=False)
            mask_loss = self.mask_loss_fn(pred_mask, fg_mask_gt) * self.bce_loss_weight

        return tuple(outs), align_loss, mask_loss


    def train(self, mode=True):
        """Convert the model into training mode while keep normalization layer
        freezed."""
        super(ResNet_FGST, self).train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, _BatchNorm):
                    m.eval()
