# Copyright (c) OpenMMLab. All rights reserved.
import warnings

import torch
import torch.nn as nn
import torch.utils.checkpoint as cp
import torch.nn.functional as F
from mmcv.cnn import build_conv_layer, build_norm_layer, build_plugin_layer
from mmengine.model import BaseModule
from torch.nn.modules.batchnorm import _BatchNorm
from torchvision import transforms

from mmdet.registry import MODELS
from ..layers import ResLayer

from transformers import ViTImageProcessor, ViTModel
import torchvision.transforms.functional as FT
import timm
from timm import create_model

class TensorTransforms:
    def __init__(self):
        self.resize_size = 518
        self.crop_size = 518
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

    def __call__(self, x):
        # 确保输入是 Tensor
        if not isinstance(x, torch.Tensor):
            raise ValueError("Input must be a torch.Tensor")

        # Resize
        x = FT.resize(x, self.resize_size)

        # CenterCrop
        x = FT.center_crop(x, self.crop_size)

        # Normalize
        x = FT.normalize(x, mean=self.mean, std=self.std)

        return x

class AODNet(nn.Module):
    def __init__(self):
        super(AODNet, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1)
        self.conv2 = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=5, padding=2)
        self.conv4 = nn.Conv2d(in_channels=6, out_channels=3, kernel_size=7, padding=3)
        self.conv5 = nn.Conv2d(in_channels=12, out_channels=3, kernel_size=3, padding=1)
        self.b = 1

    def forward(self, x):
        # x1 = F.relu(self.conv1(x))
        # x2 = F.relu(self.conv2(x1))
        # cat1 = torch.cat((x1, x2), 1)
        # x3 = F.relu(self.conv3(cat1))
        # cat2 = torch.cat((x2, x3), 1)
        # x4 = F.relu(self.conv4(cat2))
        # cat3 = torch.cat((x1, x2, x3, x4), 1)
        # k = F.relu(self.conv5(cat3))
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        cat1 = torch.cat((x1, x2), 1)
        x3 = self.conv3(cat1)
        cat2 = torch.cat((x2, x3), 1)
        x4 = self.conv4(cat2)
        cat3 = torch.cat((x1, x2, x3, x4), 1)
        k = self.conv5(cat3)

        if k.size() != x.size():
            raise Exception("k, hazy image are different sizes!")

        output = k * x - k + self.b
        # return F.relu(output)
        return output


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
class ResNet_AODNet(BaseModule):
    """ResNet backbone.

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
                 consis_loss_weight=1,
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
        super(ResNet_AODNet, self).__init__(init_cfg)
        self.consis_loss_weight = consis_loss_weight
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

        self.aod_net = AODNet()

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

        self._freeze_stages()

        self.feat_dim = self.block.expansion * base_channels * 2**(
            len(self.stage_blocks) - 1)

        self.transform = TensorTransforms()

        # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # self.latent_model = create_model('vit_small_patch14_reg4_dinov2.lvd142m',
        #                                  pretrained=True,
        #                                  features_only=True,
        #                                  pretrained_cfg_overlay=dict(
        #                                      file='/data/qinhui/codes/mmdetection/ckpt/vit_small_reg4_dinov2.bin'),
        #                                  out_indices=[3,5,8,11]
        #                                  )
        # self.latent_model.head = torch.nn.Identity()  # 移除分类头
        # self.latent_model = self.latent_model.to(device).eval()
        # for param in self.latent_model.parameters():
        #     param.requires_grad = False  # 冻结 权重

        # data_config = timm.data.resolve_model_data_config(self.latent_model)
        # self.transform = timm.data.create_transform(**data_config, is_training=False)
        # self.transform = transforms.Compose([
        #     transforms.Resize((518, 518), interpolation=transforms.InterpolationMode.BICUBIC),
        #     transforms.CenterCrop(518),
        #     transforms.ToTensor(),
        #     transforms.Normalize(mean=[0.485, 0.456, 0.40], std=[0.229, 0.224, 0.225]),
        # ])
        self.l1 = nn.L1Loss()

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

    # aod-net + reconstruction loss
    def forward(self, x):
        """Forward function."""
        if x.dim() == 5:
            x_dehaze = self.aod_net(x[0])
            consistency_loss = self.consis_loss_weight * F.mse_loss(x_dehaze, x[1])
        else:
            x_dehaze = self.aod_net(x)
            consistency_loss = None
        if self.deep_stem:
            x = self.stem(x_dehaze)
        else:
            x = self.conv1(x_dehaze)
            x = self.norm1(x)
            x = self.relu(x)
        x = self.maxpool(x)
        outs = []
        for i, layer_name in enumerate(self.res_layers):
            res_layer = getattr(self, layer_name)
            x = res_layer(x)
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs), consistency_loss


    # # aod-net + reconstruction loss + Dinov2 mask
    # def forward(self, x):
    #     """Forward function."""
    #     if x.dim() == 5:
    #         # print(x[1].max(), x[1].min())
    #         x_dehaze = self.aod_net(x[0])
    #         # consistency_loss = torch.zeros(1)
    #         # pred = self.denormalize_image(x_dehaze)
    #         # target = self.denormalize_image(x[1])
    #         # mask = self.denormalize_image(x[2])
    #         mask = x[2] / 255
    #
    #         if mask.dim() == 3:
    #             mask = mask.unsqueeze(1)
    #         mask = mask.expand_as(x_dehaze)
    #
    #         # 定义前景、背景权重
    #         w_fg = 0.7
    #         w_bg = 0.3
    #
    #         weights = mask * w_fg + (1 - mask) * w_bg  # [B,C,H,W]
    #
    #         # 计算加权 MSE
    #         eps = 1e-6
    #         num = torch.sum(((x_dehaze - x[1]) ** 2) * weights)
    #         den = torch.sum(weights) + eps
    #         weighted_mse = num / den
    #
    #         consistency_loss = weighted_mse
    #
    #         # f_hazy = self.latent_model(self.batch_transform(self.denormalize_image(x[0])))  # 雾图特征
    #         # f_dehaze = self.latent_model(self.batch_transform(self.denormalize_image(x_dehaze)))  # 去雾后图像的特征
    #         # f_clear = self.latent_model(self.batch_transform(self.denormalize_image(x[1])))
    #         #
    #         # contrast_loss = self.ContrastLoss(f_dehaze, f_clear, f_hazy)
    #         # consistency_loss = weighted_mse + 0.1 * contrast_loss
    #
    #         consistency_loss = self.consis_loss_weight * consistency_loss
    #     else:
    #         x_dehaze = self.aod_net(x)
    #         consistency_loss = None
    #     if self.deep_stem:
    #         x = self.stem(x_dehaze)
    #     else:
    #         x = self.conv1(x_dehaze)
    #         x = self.norm1(x)
    #         x = self.relu(x)
    #     x = self.maxpool(x)
    #     outs = []
    #     for i, layer_name in enumerate(self.res_layers):
    #         res_layer = getattr(self, layer_name)
    #         x = res_layer(x)
    #         if i in self.out_indices:
    #             outs.append(x)
    #     return tuple(outs), consistency_loss


    # similarity normalize
    # def forward(self, x):
    #     """Forward function."""
    #     if x.dim() == 5:
    #         x_dehaze = self.aod_net(x[0])
    #         reconstruction_loss = F.mse_loss(x_dehaze, x[1])
    #         shifted_x_dehaze = torch.roll(x_dehaze, shifts=(1, 1), dims=(3, 2))
    #         shifted_x_clear = torch.roll(x[1], shifts=(1, 1), dims=(3, 2))
    #         consistency_total = []
    #         for b in range(x_dehaze.size(0)):  # 针对每张图像单独计算
    #             x_dehaze_crop = x_dehaze[b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
    #             shifted_x_dehaze_crop = shifted_x_dehaze[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)
    #             x_clear_crop = x[1][b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
    #             shifted_x_clear_crop = shifted_x_clear[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)
    #             # x_hazy_crop = x[0][b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
    #             # shifted_x_hazy_crop = shifted_x_hazy[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)
    #
    #             # 将特征展平为 (C, H*W)
    #             x_dehaze_crop_flat = x_dehaze_crop.contiguous().view(x_dehaze_crop.size(0), -1)
    #             shifted_x_dehaze_crop_flat = shifted_x_dehaze_crop.contiguous().view(shifted_x_dehaze_crop.size(0), -1)
    #             x_clear_crop_flat = x_clear_crop.contiguous().view(x_clear_crop.size(0), -1)
    #             shifted_x_clear_crop_flat = shifted_x_clear_crop.contiguous().view(shifted_x_clear_crop.size(0), -1)
    #             # x_hazy_crop_flat = x_hazy_crop.contiguous().view(x_hazy_crop.size(0), -1)
    #             # shifted_x_hazy_crop_flat = shifted_x_hazy_crop.contiguous().view(shifted_x_hazy_crop.size(0),
    #             #                                                                  -1)
    #
    #             # 计算余弦相似度并取均值
    #             similarity_dehaze = (F.cosine_similarity(x_dehaze_crop_flat, shifted_x_dehaze_crop_flat, dim=1).mean() +
    #                                  F.cosine_similarity(x_dehaze_crop_flat, shifted_x_dehaze_crop_flat,
    #                                                      dim=0).mean()) / 2
    #             similarity_clear = (F.cosine_similarity(x_clear_crop_flat, shifted_x_clear_crop_flat, dim=1).mean() +
    #                                 F.cosine_similarity(x_clear_crop_flat, shifted_x_clear_crop_flat, dim=0).mean()) / 2
    #             # similarity_hazy = (F.cosine_similarity(x_hazy_crop_flat, shifted_x_hazy_crop_flat, dim=1).mean() +
    #             #                    F.cosine_similarity(x_hazy_crop_flat, shifted_x_hazy_crop_flat, dim=0).mean()) / 2
    #
    #             # with open("dehaze_similarities_0.14_decay976.txt", "a") as sim_file:
    #             #     sim_file.write(f"{similarity.item()}\n")
    #
    #             d_ap = F.l1_loss(similarity_dehaze, similarity_clear.detach())
    #             # d_an = F.l1_loss(similarity_hazy.detach(), similarity_dehaze)
    #             # contrastive_consistency = d_ap / (d_an + 1e-7)
    #             contrastive_consistency = d_ap
    #
    #             consistency_total.append(contrastive_consistency)
    #
    #         consistency_loss = self.consis_loss_weight * (reconstruction_loss + 0.1 * torch.stack(consistency_total).mean())
    #     else:
    #         x_dehaze = self.aod_net(x)
    #         consistency_loss = None
    #     if self.deep_stem:
    #         x = self.stem(x_dehaze)
    #     else:
    #         x = self.conv1(x_dehaze)
    #         x = self.norm1(x)
    #         x = self.relu(x)
    #     x = self.maxpool(x)
    #     outs = []
    #     for i, layer_name in enumerate(self.res_layers):
    #         res_layer = getattr(self, layer_name)
    #         x = res_layer(x)
    #         if i in self.out_indices:
    #             outs.append(x)
    #     return tuple(outs), consistency_loss

    def train(self, mode=True):
        """Convert the model into training mode while keep normalization layer
        freezed."""
        super(ResNet_AODNet, self).train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, _BatchNorm):
                    m.eval()

    def denormalize_image(self, x):
        mean = torch.tensor([123.675, 116.28, 103.53], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([58.395, 57.12, 57.375], device=x.device).view(1, 3, 1, 1)
        x = x * std + mean  # 反归一化
        x = torch.clamp(x, 0, 255)  # 限制数值范围
        # print(x.max())
        return x

    def batch_transform(self, batch_tensor):
        # 确保输入是 Tensor
        if not isinstance(batch_tensor, torch.Tensor):
            raise ValueError("Input must be a torch.Tensor")

        # 对每个样本单独处理
        transformed_batch = []
        for tensor in batch_tensor:
            transformed_tensor = self.transform(tensor)  # 使用之前的 transform
            transformed_batch.append(transformed_tensor)

        # 将列表转换为 Tensor
        return torch.stack(transformed_batch)

    def ContrastLoss(self, a, p, n, mode='l1'):
        # weights = [1.0/16, 1.0/8, 1.0/4, 1.0]
        weights = [1.0, 1.0 / 2, 1.0 / 4, 1.0 / 8]
        contrast_loss = 0
        # for i in range(len(a)):
        #     if mode == "l1":
        #         d_ap = self.l1(a[i], p[i].detach())
        #         d_an = self.l1(a[i], n[i].detach())
        #     elif mode == 'l2':
        #         d_ap = nn.MSELoss(a[i], p[i].detach())
        #         d_an = nn.MSELoss(a[i], n[i].detach())
        #     elif mode == 'cs':
        #         pass

        for i in range(len(a)):
            if mode == "l1":
                d_ap = self.l1(a[i], p[i].detach())
                d_an = self.l1(a[i], n[i].detach())
            elif mode == 'l2':
                d_ap = nn.MSELoss(a[i], p[i].detach())
                d_an = nn.MSELoss(a[i], n[i].detach())
            elif mode == 'cs':
                pass

            contrast_loss += weights[i] * d_ap / (d_an + 1e-7)

        return contrast_loss