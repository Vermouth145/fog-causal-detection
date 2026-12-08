# Copyright (c) OpenMMLab. All rights reserved.
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import cv2
import math
import warnings
from typing import Optional, Sequence, Tuple, Union
import numpy as np

import torch
import torch.nn.functional as F
from mmcv.cnn import (Linear, build_activation_layer, build_conv_layer,
                      build_norm_layer)
from mmcv.cnn.bricks.drop import Dropout
from mmengine.model import BaseModule, ModuleList
from mmengine.utils import to_2tuple
from torch import Tensor, nn

from mmdet.registry import MODELS
from mmdet.utils import OptConfigType, OptMultiConfig

# from transformers import ViTModel, ViTConfig
from transformers import ViTImageProcessor, ViTModel
from timm import create_model
import matplotlib.pyplot as plt
from datetime import datetime
import torchvision.transforms.functional as FT


class SimilarityLoss(nn.Module):
    def __init__(self, total_epochs=12, target_factor=0.97):
        super(SimilarityLoss, self).__init__()
        self.total_epochs = total_epochs
        self.target_factor = target_factor  # 目标损失的系数

    def forward(self, similarity_current):
        """
        计算目标损失与当前损失之间的差异，并返回损失。

        Args:
            current_loss (tensor): 当前计算的损失值。
            current_epoch (int): 当前的epoch，决定目标损失的衰减。

        Returns:
            loss (tensor): 最终的损失值，包含了目标损失的差异。
        """
        # 获取当前epoch的目标损失
        target_similarity = torch.exp(torch.log(torch.tensor(self.target_factor)) / torch.tensor(self.total_epochs)) * similarity_current
        loss_l1 = F.l1_loss(similarity_current, target_similarity) * 10
        # loss_diff = torch.exp(self.initial_loss * decay_factor) + 1e-5

        return loss_l1  # 求平均值


class MultiScalePerceptualLoss(nn.Module):
    def __init__(self, vit_model_name='google/vit-base-patch16-224-in21k', use_layers=None, loss_type='mse'):
        """
        Args:
            vit_model_name (str): ViT 模型名称，用于加载预训练模型。
            use_layers (list): 使用的层索引（多尺度特征提取）。
            loss_type (str): 损失类型，支持 'mse' 或 'l1'。
        """
        super(MultiScalePerceptualLoss, self).__init__()

        # 加载 ViT 模型
        self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k").cuda()
        self.processor = ViTImageProcessor.from_pretrained('google/vit-base-patch16-224-in21k')
        self.use_layers = use_layers if use_layers is not None else [0, 3, 6]  # 默认选取前 3 个 Block
        self.loss_type = loss_type

        # 冻结 ViT 参数
        for param in self.vit.parameters():
            param.requires_grad = False

    def preprocess_input(self, x, target_size=224):
        """
        对输入进行动态标准化和调整大小。
        Args:
            x (tensor): 输入图像 (B, C, H, W)
            target_size (int): 目标大小，默认 224。
        Returns:
            tensor: 标准化后的图像 (B, C, target_size, target_size)
        """
        # 使用 .amin() 和 .amax() 计算动态范围，避免错误
        min_val = x.amin(dim=(-1, -2), keepdim=True)  # 计算 H, W 维度的最小值
        max_val = x.amax(dim=(-1, -2), keepdim=True)  # 计算 H, W 维度的最大值

        # 动态标准化到 [0, 1]
        x = (x - min_val) / (max_val - min_val + 1e-6)

        # 调整大小
        x = F.interpolate(x, size=(target_size, target_size), mode='bilinear', align_corners=False)
        return x

    # def preprocess_input(self, x, target_size=224):
    #     """
    #     对输入进行动态标准化和调整大小。
    #     Args:
    #         x (tensor): 输入图像 (B, C, H, W)
    #         target_size (int): 目标大小，默认 224。
    #     Returns:
    #         tensor: 标准化后的图像 (B, C, target_size, target_size)
    #     """
    #     # 对输入图像进行动态标准化到 [0, 1]
    #     x = (x - x.min(dim=(-1, -2), keepdim=True).values) / (
    #         x.max(dim=(-1, -2), keepdim=True).values - x.min(dim=(-1, -2), keepdim=True).values + 1e-6
    #     )
    #     # 调整大小
    #     x = F.interpolate(x, size=(target_size, target_size), mode='bilinear', align_corners=False)
    #     return x

    def extract_multi_scale_features(self, x):
        """
        提取 ViT 的多尺度特征。
        Args:
            x (tensor): 标准化后的输入图像 (B, C, target_size, target_size)
        Returns:
            list[tensor]: 每个层的特征 (B, num_patches, embed_dims)
        """
        features = []
        hidden_states = self.vit(x, output_hidden_states=True).hidden_states
        for layer_idx in self.use_layers:
            features.append(hidden_states[layer_idx])
        return features

    def compute_loss(self, dehazed_features, hazy_features):
        """
        计算去雾特征和有雾特征之间的多尺度损失。
        Args:
            dehazed_features (list): 去雾特征列表。
            hazy_features (list): 有雾特征列表。
        Returns:
            tensor: 多尺度感知损失。
        """
        loss = 0
        for dehazed, hazy in zip(dehazed_features, hazy_features):
            if self.loss_type == 'mse':
                loss += F.mse_loss(dehazed, hazy)
            elif self.loss_type == 'l1':
                loss += F.l1_loss(dehazed, hazy)
            else:
                raise ValueError("Unsupported loss type: choose 'mse' or 'l1'.")
        return loss

    def forward(self, x_dehaze, x_hazy):
        """
        Args:
            x_dehaze (tensor): 去雾后的图像 (B, C, H, W)
            x_hazy (tensor): 有雾的图像 (B, C, H, W)
        Returns:
            tensor: 感知损失。
        """
        # 预处理输入
        # x_dehaze = self.processor(x_dehaze, do_rescale=False, return_tensors="pt")
        # x_hazy = self.processor(x_hazy, do_rescale=False, return_tensors="pt")
        x_dehaze = self.preprocess_input(x_dehaze)
        x_hazy = self.preprocess_input(x_hazy)

        # 提取多尺度特征
        dehazed_features = self.extract_multi_scale_features(x_dehaze)
        hazy_features = self.extract_multi_scale_features(x_hazy)

        # 计算多尺度感知损失
        loss = 10 / (self.compute_loss(dehazed_features, hazy_features) + 1e-7)
        return loss


def nlc_to_nchw(x: Tensor, hw_shape: Sequence[int]) -> Tensor:
    """Convert [N, L, C] shape tensor to [N, C, H, W] shape tensor.

    Args:
        x (Tensor): The input tensor of shape [N, L, C] before conversion.
        hw_shape (Sequence[int]): The height and width of output feature map.

    Returns:
        Tensor: The output tensor of shape [N, C, H, W] after conversion.
    """
    H, W = hw_shape
    assert len(x.shape) == 3
    B, L, C = x.shape
    assert L == H * W, 'The seq_len does not match H, W'
    return x.transpose(1, 2).reshape(B, C, H, W).contiguous()


def nchw_to_nlc(x):
    """Flatten [N, C, H, W] shape tensor to [N, L, C] shape tensor.

    Args:
        x (Tensor): The input tensor of shape [N, C, H, W] before conversion.

    Returns:
        Tensor: The output tensor of shape [N, L, C] after conversion.
    """
    assert len(x.shape) == 4
    return x.flatten(2).transpose(1, 2).contiguous()


def coordinate_to_encoding(coord_tensor: Tensor,
                           num_feats: int = 128,
                           temperature: int = 10000,
                           scale: float = 2 * math.pi):
    """Convert coordinate tensor to positional encoding.

    Args:
        coord_tensor (Tensor): Coordinate tensor to be converted to
            positional encoding. With the last dimension as 2 or 4.
        num_feats (int, optional): The feature dimension for each position
            along x-axis or y-axis. Note the final returned dimension
            for each position is 2 times of this value. Defaults to 128.
        temperature (int, optional): The temperature used for scaling
            the position embedding. Defaults to 10000.
        scale (float, optional): A scale factor that scales the position
            embedding. The scale will be used only when `normalize` is True.
            Defaults to 2*pi.
    Returns:
        Tensor: Returned encoded positional tensor.
    """
    dim_t = torch.arange(
        num_feats, dtype=torch.float32, device=coord_tensor.device)
    dim_t = temperature**(2 * (dim_t // 2) / num_feats)
    x_embed = coord_tensor[..., 0] * scale
    y_embed = coord_tensor[..., 1] * scale
    pos_x = x_embed[..., None] / dim_t
    pos_y = y_embed[..., None] / dim_t
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()),
                        dim=-1).flatten(2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()),
                        dim=-1).flatten(2)
    if coord_tensor.size(-1) == 2:
        pos = torch.cat((pos_y, pos_x), dim=-1)
    elif coord_tensor.size(-1) == 4:
        w_embed = coord_tensor[..., 2] * scale
        pos_w = w_embed[..., None] / dim_t
        pos_w = torch.stack((pos_w[..., 0::2].sin(), pos_w[..., 1::2].cos()),
                            dim=-1).flatten(2)

        h_embed = coord_tensor[..., 3] * scale
        pos_h = h_embed[..., None] / dim_t
        pos_h = torch.stack((pos_h[..., 0::2].sin(), pos_h[..., 1::2].cos()),
                            dim=-1).flatten(2)

        pos = torch.cat((pos_y, pos_x, pos_w, pos_h), dim=-1)
    else:
        raise ValueError('Unknown pos_tensor shape(-1):{}'.format(
            coord_tensor.size(-1)))
    return pos


def inverse_sigmoid(x: Tensor, eps: float = 1e-5) -> Tensor:
    """Inverse function of sigmoid.

    Args:
        x (Tensor): The tensor to do the inverse.
        eps (float): EPS avoid numerical overflow. Defaults 1e-5.
    Returns:
        Tensor: The x has passed the inverse function of sigmoid, has the same
        shape with input.
    """
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1 / x2)


class AdaptivePadding(nn.Module):
    """Applies padding to input (if needed) so that input can get fully covered
    by filter you specified. It support two modes "same" and "corner". The
    "same" mode is same with "SAME" padding mode in TensorFlow, pad zero around
    input. The "corner"  mode would pad zero to bottom right.

    Args:
        kernel_size (int | tuple): Size of the kernel:
        stride (int | tuple): Stride of the filter. Default: 1:
        dilation (int | tuple): Spacing between kernel elements.
            Default: 1
        padding (str): Support "same" and "corner", "corner" mode
            would pad zero to bottom right, and "same" mode would
            pad zero around input. Default: "corner".
    Example:
        >>> kernel_size = 16
        >>> stride = 16
        >>> dilation = 1
        >>> input = torch.rand(1, 1, 15, 17)
        >>> adap_pad = AdaptivePadding(
        >>>     kernel_size=kernel_size,
        >>>     stride=stride,
        >>>     dilation=dilation,
        >>>     padding="corner")
        >>> out = adap_pad(input)
        >>> assert (out.shape[2], out.shape[3]) == (16, 32)
        >>> input = torch.rand(1, 1, 16, 17)
        >>> out = adap_pad(input)
        >>> assert (out.shape[2], out.shape[3]) == (16, 32)
    """

    def __init__(self, kernel_size=1, stride=1, dilation=1, padding='corner'):

        super(AdaptivePadding, self).__init__()

        assert padding in ('same', 'corner')

        kernel_size = to_2tuple(kernel_size)
        stride = to_2tuple(stride)
        padding = to_2tuple(padding)
        dilation = to_2tuple(dilation)

        self.padding = padding
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation

    def get_pad_shape(self, input_shape):
        input_h, input_w = input_shape
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride
        output_h = math.ceil(input_h / stride_h)
        output_w = math.ceil(input_w / stride_w)
        pad_h = max((output_h - 1) * stride_h +
                    (kernel_h - 1) * self.dilation[0] + 1 - input_h, 0)
        pad_w = max((output_w - 1) * stride_w +
                    (kernel_w - 1) * self.dilation[1] + 1 - input_w, 0)
        return pad_h, pad_w

    def forward(self, x):
        pad_h, pad_w = self.get_pad_shape(x.size()[-2:])
        if pad_h > 0 or pad_w > 0:
            if self.padding == 'corner':
                x = F.pad(x, [0, pad_w, 0, pad_h])
            elif self.padding == 'same':
                x = F.pad(x, [
                    pad_w // 2, pad_w - pad_w // 2, pad_h // 2,
                    pad_h - pad_h // 2
                ])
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


class LightweightDehazeBlock(nn.Module):
    def __init__(self, in_channels=3, out_channels=4, expansion=4, reduction=3):
        """
        轻量级去雾核心模块
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            expansion: 中间层通道扩展倍数 (降低计算量关键)
            reduction: 通道注意力压缩比
        """
        super().__init__()

        # 动态卷积层 (替代普通卷积)
        self.dynamic_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, 3, padding=1, groups=in_channels, bias=False),
            nn.GELU(),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, 3,
                      padding=1, groups=in_channels * expansion, dilation=2, bias=False),
            nn.GELU(),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, 3,
                      padding=1, groups=in_channels * expansion, bias=False),  # 深度可分离卷积
        )

        # 通道注意力 + 特征融合
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels * expansion, (in_channels * expansion) // reduction, 1),
            nn.Conv2d((in_channels * expansion) // reduction, in_channels * expansion, 1),
            nn.Sigmoid()
        )

        # 特征投影层
        self.proj = nn.Conv2d(in_channels * expansion, out_channels, 1, bias=False)

        # 残差连接预处理
        # self.res_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

        # # 初始化权重
        # self._init_weights()

    # def _init_weights(self):
    #     for m in self.modules():
    #         if isinstance(m, nn.Conv2d):
    #             nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='gelu')
    #             if m.bias is not None:
    #                 nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Input shape: (B, C, H, W)
        Output shape: (B, C, H, W)
        """
        # residual = self.res_conv(x)

        # 动态卷积特征提取
        feat = self.dynamic_conv(x)

        # 通道注意力增强
        att = self.channel_att(feat)
        feat = feat * att

        # 特征投影
        feat = self.proj(feat)

        # # 残差连接
        # return F.gelu(feat + residual)

        return feat


class TensorTransforms:
    def __init__(self):
        self.resize_size = 224
        self.crop_size = 224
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


class Patch_Dehaze_Embed(BaseModule):
    """Image to Patch Embedding.

    We use a conv layer to implement PatchEmbed.

    Args:
        in_channels (int): The num of input channels. Default: 3
        embed_dims (int): The dimensions of embedding. Default: 768
        conv_type (str): The config dict for embedding
            conv layer type selection. Default: "Conv2d.
        kernel_size (int): The kernel_size of embedding conv. Default: 16.
        stride (int): The slide stride of embedding conv.
            Default: None (Would be set as `kernel_size`).
        padding (int | tuple | string ): The padding length of
            embedding conv. When it is a string, it means the mode
            of adaptive padding, support "same" and "corner" now.
            Default: "corner".
        dilation (int): The dilation rate of embedding conv. Default: 1.
        bias (bool): Bias of embed conv. Default: True.
        norm_cfg (dict, optional): Config dict for normalization layer.
            Default: None.
        input_size (int | tuple | None): The size of input, which will be
            used to calculate the out size. Only work when `dynamic_size`
            is False. Default: None.
        init_cfg (`mmengine.ConfigDict`, optional): The Config for
            initialization. Default: None.
    """

    def __init__(self,
                 in_channels: int = 3,
                 embed_dims: int = 768,
                 conv_type: str = 'Conv2d',
                 kernel_size: int = 16,
                 stride: int = 16,
                 padding: Union[int, tuple, str] = 'corner',
                 dilation: int = 1,
                 bias: bool = True,
                 norm_cfg: OptConfigType = None,
                 input_size: Union[int, tuple] = None,
                 init_cfg: OptConfigType = None) -> None:
        super(Patch_Dehaze_Embed, self).__init__(init_cfg=init_cfg)

        self.embed_dims = embed_dims
        if stride is None:
            stride = kernel_size

        kernel_size = to_2tuple(kernel_size)
        stride = to_2tuple(stride)
        dilation = to_2tuple(dilation)

        if isinstance(padding, str):
            self.adap_padding = AdaptivePadding(
                kernel_size=kernel_size,
                stride=stride,
                dilation=dilation,
                padding=padding)
            # disable the padding of conv
            padding = 0
        else:
            self.adap_padding = None
        padding = to_2tuple(padding)

        self.projection = build_conv_layer(
            dict(type=conv_type),
            in_channels=in_channels,
            out_channels=embed_dims,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias)

        # Predict K(x)=1/t(x)-1 and B(x)=-(1/t(x)-1)A according to soft constraint from DehazeFormer
        # self.scat_pred = build_conv_layer(
        #     dict(type=conv_type),
        #     in_channels=embed_dims,
        #     out_channels=4,
        #     kernel_size=3,
        #     stride=1,
        #     padding=1)
        # self.scat_pred = nn.Sequential(
        #     nn.Conv2d(3, 96, kernel_size=3, padding=1, padding_mode='reflect'),
        #     nn.Conv2d(96, 4, kernel_size=3, padding=1, padding_mode='reflect'))

        # self.ds_scat_pred = nn.Sequential(
        #     nn.MaxPool2d(kernel_size=kernel_size, stride=stride),
        #     nn.Conv2d(3, 4, kernel_size=3, padding=1, padding_mode='reflect'))

        self.aod_net = AODNet()
        # self.dehaze_module = LightweightDehazeBlock()

        # self.transform = TensorTransforms()
        # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # self.latent_model = create_model(
        #     'swin_tiny_patch4_window7_224.ms_in1k',
        #     pretrained=True,
        #     features_only=True,
        #     pretrained_cfg_overlay=dict(file='/data/qinhui/codes/mmdetection/ckpt/swin-t-pytorch_model_ms1k.bin')
        # )

        # self.latent_model = create_model(
        #     'swin_large_patch4_window12_384.ms_in22k',
        #     pretrained=True,
        #     features_only=True,
        # )

        # self.latent_model = create_model('vit_large_patch14_reg4_dinov2.lvd142m',
        #                                  pretrained=True,
        #                                  pretrained_cfg_overlay=dict(
        #                                      file='/data/qinhui/codes/mmdetection/ckpt/vit_large_reg4_dinov2.bin')
        #                                  )


        # self.latent_model.head = torch.nn.Identity()  # 移除分类头
        # self.latent_model = self.latent_model.to(device).eval()
        # for param in self.latent_model.parameters():
        #     param.requires_grad = False  # 冻结 Swin-Tiny 权重

        # self.l1 = nn.L1Loss()

        if norm_cfg is not None:
            self.norm = build_norm_layer(norm_cfg, embed_dims)[1]
        else:
            self.norm = None

        if input_size:
            input_size = to_2tuple(input_size)
            # `init_out_size` would be used outside to
            # calculate the num_patches
            # when `use_abs_pos_embed` outside
            self.init_input_size = input_size
            if self.adap_padding:
                pad_h, pad_w = self.adap_padding.get_pad_shape(input_size)
                input_h, input_w = input_size
                input_h = input_h + pad_h
                input_w = input_w + pad_w
                input_size = (input_h, input_w)

            # https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
            h_out = (input_size[0] + 2 * padding[0] - dilation[0] *
                     (kernel_size[0] - 1) - 1) // stride[0] + 1
            w_out = (input_size[1] + 2 * padding[1] - dilation[1] *
                     (kernel_size[1] - 1) - 1) // stride[1] + 1
            self.init_out_size = (h_out, w_out)
        else:
            self.init_input_size = None
            self.init_out_size = None

    # aod-net + reconstruction loss + Dinov2 mask
    # def forward(self, x: Tensor) -> Tuple[Tensor, Tuple[int]]:
    #     """
    #     Args:
    #         x (Tensor): Has shape (B, C, H, W). In most case, C is 3.
    #
    #     Returns:
    #         tuple: Contains merged results and its spatial shape.
    #
    #             - x (Tensor): Has shape (B, out_h * out_w, embed_dims)
    #             - out_size (tuple[int]): Spatial shape of x, arrange as
    #                 (out_h, out_w).
    #     """
    #
    #     # no extra clear image
    #     # if self.adap_padding:
    #     #     x = self.adap_padding(x)
    #
    #     # scat_params = self.scat_pred(x)
    #     # K, B = torch.split(scat_params, (1, 3), dim=1)
    #     # x = K * x + B + x
    #
    #     # ds_scat_params = self.ds_scat_pred(x)
    #     # scat_params = F.interpolate(ds_scat_params, size=(x.size(2), x.size(3)), mode='bilinear', align_corners=False)
    #     # K, B = torch.split(scat_params, (1, 3), dim=1)
    #     # x = K * x + B + x
    #
    #     # paired hazy and clear images
    #     if x.dim() == 5:
    #         if self.adap_padding:
    #             # shifted_x_hazy = torch.roll(x[0], shifts=(1, 1), dims=(3, 2))
    #             x = [self.adap_padding(x[i]) for i in range(x.shape[0])]
    #             x_dehaze = self.aod_net(x[0])
    #
    #             pred = self.denormalize_image(x_dehaze)
    #             target = self.denormalize_image(x[1])
    #             mask = x[2]
    #
    #             if mask.dim() == 3:
    #                 mask = mask.unsqueeze(1)
    #             mask = mask.expand_as(pred)
    #
    #             # 定义前景、背景权重
    #             w_fg = 1.0
    #             w_bg = 0.1
    #
    #             weights = mask * w_fg + (1 - mask) * w_bg  # [B,C,H,W]
    #
    #             # 计算加权 MSE
    #             eps = 1e-6
    #             num = torch.sum(((pred - target) ** 2) * weights)
    #             den = torch.sum(weights) + eps
    #             weighted_mse = num / den
    #
    #             consistency_loss = weighted_mse
    #         #     x_dehaze = x[0]
    #         #     reconstruction_loss = F.mse_loss(x_dehaze, x[1])
    #         #     consistency_loss = F.mse_loss(self.denormalize_image(x_dehaze),
    #         #                                   self.denormalize_image(x[1]))
    #
    #             # shifted_x_dehaze = torch.roll(x_dehaze, shifts=(1, 1), dims=(3, 2))
    #             # shifted_x_clear = torch.roll(x[1], shifts=(1, 1), dims=(3, 2))
    #             # consistency_total = []
    #             # for b in range(x_dehaze.size(0)):  # 针对每张图像单独计算
    #             #     x_dehaze_crop = x_dehaze[b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
    #             #     shifted_x_dehaze_crop = shifted_x_dehaze[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)
    #             #     x_clear_crop = x[1][b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
    #             #     shifted_x_clear_crop = shifted_x_clear[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)
    #             #     x_hazy_crop = x[0][b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
    #             #     shifted_x_hazy_crop = shifted_x_hazy[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)
    #             #
    #             #     # 将特征展平为 (C, H*W)
    #             #     x_dehaze_crop_flat = x_dehaze_crop.contiguous().view(x_dehaze_crop.size(0), -1)
    #             #     shifted_x_dehaze_crop_flat = shifted_x_dehaze_crop.contiguous().view(shifted_x_dehaze_crop.size(0), -1)
    #             #     x_clear_crop_flat = x_clear_crop.contiguous().view(x_clear_crop.size(0), -1)
    #             #     shifted_x_clear_crop_flat = shifted_x_clear_crop.contiguous().view(shifted_x_clear_crop.size(0), -1)
    #             #     x_hazy_crop_flat = x_hazy_crop.contiguous().view(x_hazy_crop.size(0), -1)
    #             #     shifted_x_hazy_crop_flat = shifted_x_hazy_crop.contiguous().view(shifted_x_hazy_crop.size(0),
    #             #                                                                          -1)
    #             #
    #             #     # 计算余弦相似度并取均值
    #             #     similarity_dehaze = (F.cosine_similarity(x_dehaze_crop_flat, shifted_x_dehaze_crop_flat, dim=1).mean() +
    #             #                   F.cosine_similarity(x_dehaze_crop_flat, shifted_x_dehaze_crop_flat, dim=0).mean()) / 2
    #             #     similarity_clear = (F.cosine_similarity(x_clear_crop_flat, shifted_x_clear_crop_flat, dim=1).mean() +
    #             #                   F.cosine_similarity(x_clear_crop_flat, shifted_x_clear_crop_flat, dim=0).mean()) / 2
    #             #     similarity_hazy = (F.cosine_similarity(x_hazy_crop_flat, shifted_x_hazy_crop_flat, dim=1).mean() +
    #             #                   F.cosine_similarity(x_hazy_crop_flat, shifted_x_hazy_crop_flat, dim=0).mean()) / 2
    #             #
    #             #     # with open("dehaze_similarities_0.14_decay976.txt", "a") as sim_file:
    #             #     #     sim_file.write(f"{similarity.item()}\n")
    #             #
    #             #     d_ap = F.l1_loss(similarity_dehaze, similarity_clear.detach())
    #             #     # d_an = F.l1_loss(similarity_hazy.detach(), similarity_dehaze)
    #             #     # contrastive_consistency = d_ap / (d_an + 1e-7)
    #             #     contrastive_consistency = d_ap
    #             #
    #             #
    #             #     # 幅值损失
    #             #     # magnitude_diff = torch.abs(original_flat.norm(dim=1) - shifted_flat.norm(dim=1)).mean()
    #             #     # consistency_per_img += 0.1 * magnitude_diff
    #             #
    #             #     consistency_total.append(contrastive_consistency)
    #             #
    #             # consistency_loss = reconstruction_loss + 1 * torch.stack(consistency_total).mean()
    #     else:
    #         if self.adap_padding:
    #             x = self.adap_padding(x)
    #             x_dehaze = self.aod_net(x)
    #             consistency_loss = None
    #
    #     # consistency_loss = F.mse_loss(x_dehaze, x[1])
    #     # consistency_loss = None
    #
    #     # similarity loss by shifting dehazed img
    #     #
    #     # shifted_features = torch.roll(x_dehaze, shifts=(1, 1), dims=(3, 2))
    #     #
    #     # consistency_total = []
    #     # for b in range(x_dehaze.size(0)):  # 针对每张图像单独计算
    #     #     original = x_dehaze[b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
    #     #     shifted = shifted_features[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)
    #     #
    #     #     # 将特征展平为 (C, H*W)
    #     #     original_flat = 255 * original.contiguous().view(original.size(0), -1)
    #     #     shifted_flat = 255 * shifted.contiguous().view(shifted.size(0), -1)
    #     #
    #     #     # 计算余弦相似度并取均值
    #     #     similarity = - torch.log(1 - (F.cosine_similarity(original_flat, shifted_flat, dim=1).mean() +
    #     #                   F.cosine_similarity(original_flat, shifted_flat, dim=0).mean()) / 2 + 1e-6)
    #     #
    #     #     # similarity = F.cosine_similarity(original_flat, shifted_flat, dim=1).mean()
    #     #
    #     #     loss_calculator = SimilarityLoss()
    #     #     consistency_per_img = loss_calculator(similarity)
    #     #
    #     #     consistency_total.append(consistency_per_img)
    #     #
    #     # consistency_loss = torch.stack(consistency_total).mean()
    #
    #
    #     # 利用ViT中间特征作为latent space，构造感知损失
    #
    #     # perceptual_loss_fn = MultiScalePerceptualLoss(
    #     #     vit_model_name='google/vit-base-patch16-224-in21k',
    #     #     use_layers=[0, 3, 6],  # 使用多尺度特征
    #     #     loss_type='mse'  # 损失类型
    #     # )
    #     #
    #     # perceptual_loss = perceptual_loss_fn(x_dehaze, x.detach())
    #
    #     x_dehaze = self.projection(x_dehaze)
    #
    #     out_size = (x_dehaze.shape[2], x_dehaze.shape[3])
    #     x_dehaze = x_dehaze.flatten(2).transpose(1, 2)
    #     if self.norm is not None:
    #         x_dehaze = self.norm(x_dehaze)
    #     return x_dehaze, out_size, consistency_loss

    # aod-net + reconstruction loss
    def forward(self, x: Tensor) -> Tuple[Tensor, Tuple[int]]:
        """
        Args:
            x (Tensor): Has shape (B, C, H, W). In most case, C is 3.

        Returns:
            tuple: Contains merged results and its spatial shape.

                - x (Tensor): Has shape (B, out_h * out_w, embed_dims)
                - out_size (tuple[int]): Spatial shape of x, arrange as
                    (out_h, out_w).
        """

        # no extra clear image
        # if self.adap_padding:
        #     x = self.adap_padding(x)

        # scat_params = self.scat_pred(x)
        # K, B = torch.split(scat_params, (1, 3), dim=1)
        # x = K * x + B + x

        # ds_scat_params = self.ds_scat_pred(x)
        # scat_params = F.interpolate(ds_scat_params, size=(x.size(2), x.size(3)), mode='bilinear', align_corners=False)
        # K, B = torch.split(scat_params, (1, 3), dim=1)
        # x = K * x + B + x

        # paired hazy and clear images
        if x.dim() == 5:
            if self.adap_padding:
                # shifted_x_hazy = torch.roll(x[0], shifts=(1, 1), dims=(3, 2))
                x = [self.adap_padding(x[i]) for i in range(x.shape[0])]
                x_dehaze = self.aod_net(x[0])
            #     x_dehaze = x[0]
            #     reconstruction_loss = F.mse_loss(x_dehaze, x[1])
                consistency_loss = F.mse_loss(self.denormalize_image(x_dehaze),
                                              self.denormalize_image(x[1]))

                # shifted_x_dehaze = torch.roll(x_dehaze, shifts=(1, 1), dims=(3, 2))
                # shifted_x_clear = torch.roll(x[1], shifts=(1, 1), dims=(3, 2))
                # consistency_total = []
                # for b in range(x_dehaze.size(0)):  # 针对每张图像单独计算
                #     x_dehaze_crop = x_dehaze[b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
                #     shifted_x_dehaze_crop = shifted_x_dehaze[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)
                #     x_clear_crop = x[1][b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
                #     shifted_x_clear_crop = shifted_x_clear[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)
                #     x_hazy_crop = x[0][b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
                #     shifted_x_hazy_crop = shifted_x_hazy[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)
                #
                #     # 将特征展平为 (C, H*W)
                #     x_dehaze_crop_flat = x_dehaze_crop.contiguous().view(x_dehaze_crop.size(0), -1)
                #     shifted_x_dehaze_crop_flat = shifted_x_dehaze_crop.contiguous().view(shifted_x_dehaze_crop.size(0), -1)
                #     x_clear_crop_flat = x_clear_crop.contiguous().view(x_clear_crop.size(0), -1)
                #     shifted_x_clear_crop_flat = shifted_x_clear_crop.contiguous().view(shifted_x_clear_crop.size(0), -1)
                #     x_hazy_crop_flat = x_hazy_crop.contiguous().view(x_hazy_crop.size(0), -1)
                #     shifted_x_hazy_crop_flat = shifted_x_hazy_crop.contiguous().view(shifted_x_hazy_crop.size(0),
                #                                                                          -1)
                #
                #     # 计算余弦相似度并取均值
                #     similarity_dehaze = (F.cosine_similarity(x_dehaze_crop_flat, shifted_x_dehaze_crop_flat, dim=1).mean() +
                #                   F.cosine_similarity(x_dehaze_crop_flat, shifted_x_dehaze_crop_flat, dim=0).mean()) / 2
                #     similarity_clear = (F.cosine_similarity(x_clear_crop_flat, shifted_x_clear_crop_flat, dim=1).mean() +
                #                   F.cosine_similarity(x_clear_crop_flat, shifted_x_clear_crop_flat, dim=0).mean()) / 2
                #     similarity_hazy = (F.cosine_similarity(x_hazy_crop_flat, shifted_x_hazy_crop_flat, dim=1).mean() +
                #                   F.cosine_similarity(x_hazy_crop_flat, shifted_x_hazy_crop_flat, dim=0).mean()) / 2
                #
                #     # with open("dehaze_similarities_0.14_decay976.txt", "a") as sim_file:
                #     #     sim_file.write(f"{similarity.item()}\n")
                #
                #     d_ap = F.l1_loss(similarity_dehaze, similarity_clear.detach())
                #     # d_an = F.l1_loss(similarity_hazy.detach(), similarity_dehaze)
                #     # contrastive_consistency = d_ap / (d_an + 1e-7)
                #     contrastive_consistency = d_ap
                #
                #
                #     # 幅值损失
                #     # magnitude_diff = torch.abs(original_flat.norm(dim=1) - shifted_flat.norm(dim=1)).mean()
                #     # consistency_per_img += 0.1 * magnitude_diff
                #
                #     consistency_total.append(contrastive_consistency)
                #
                # consistency_loss = reconstruction_loss + 1 * torch.stack(consistency_total).mean()
        else:
            if self.adap_padding:
                x = self.adap_padding(x)
                x_dehaze = self.aod_net(x)
                consistency_loss = None

        # consistency_loss = F.mse_loss(x_dehaze, x[1])
        # consistency_loss = None

        # similarity loss by shifting dehazed img
        #
        # shifted_features = torch.roll(x_dehaze, shifts=(1, 1), dims=(3, 2))
        #
        # consistency_total = []
        # for b in range(x_dehaze.size(0)):  # 针对每张图像单独计算
        #     original = x_dehaze[b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
        #     shifted = shifted_features[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)
        #
        #     # 将特征展平为 (C, H*W)
        #     original_flat = 255 * original.contiguous().view(original.size(0), -1)
        #     shifted_flat = 255 * shifted.contiguous().view(shifted.size(0), -1)
        #
        #     # 计算余弦相似度并取均值
        #     similarity = - torch.log(1 - (F.cosine_similarity(original_flat, shifted_flat, dim=1).mean() +
        #                   F.cosine_similarity(original_flat, shifted_flat, dim=0).mean()) / 2 + 1e-6)
        #
        #     # similarity = F.cosine_similarity(original_flat, shifted_flat, dim=1).mean()
        #
        #     loss_calculator = SimilarityLoss()
        #     consistency_per_img = loss_calculator(similarity)
        #
        #     consistency_total.append(consistency_per_img)
        #
        # consistency_loss = torch.stack(consistency_total).mean()


        # 利用ViT中间特征作为latent space，构造感知损失

        # perceptual_loss_fn = MultiScalePerceptualLoss(
        #     vit_model_name='google/vit-base-patch16-224-in21k',
        #     use_layers=[0, 3, 6],  # 使用多尺度特征
        #     loss_type='mse'  # 损失类型
        # )
        #
        # perceptual_loss = perceptual_loss_fn(x_dehaze, x.detach())

        x_dehaze = self.projection(x_dehaze)

        out_size = (x_dehaze.shape[2], x_dehaze.shape[3])
        x_dehaze = x_dehaze.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x_dehaze = self.norm(x_dehaze)
        return x_dehaze, out_size, consistency_loss


    # aod-net + contrastive perceptual loss
    # def forward(self, x: Tensor) -> Tuple[Tensor, Tuple[int]]:
    #     """
    #     Args:
    #         x (Tensor): Has shape (B, C, H, W). In most case, C is 3.
    #
    #     Returns:
    #         tuple: Contains merged results and its spatial shape.
    #
    #             - x (Tensor): Has shape (B, out_h * out_w, embed_dims)
    #             - out_size (tuple[int]): Spatial shape of x, arrange as
    #                 (out_h, out_w).
    #     """
    #
    #     # paired hazy and clear images
    #     if x.dim() == 5:
    #         if self.adap_padding:
    #             x = [self.adap_padding(x[i]) for i in range(x.shape[0])]
    #             # x_dehaze = self.aod_net(x[0])
    #             feat = self.dehaze_module(x[0])
    #             K, B = torch.split(feat, (1, 3), dim=1)
    #             K = self.adap_padding(K)
    #             B = self.adap_padding(B)
    #
    #             x_dehaze = K * x[0] - B + x[0]
    #
    #
    #             f_hazy = self.latent_model(self.batch_transform(self.denormalize_image(x[0])))  # 雾图特征
    #             f_dehaze = self.latent_model(self.batch_transform(self.denormalize_image(x_dehaze)))  # 去雾后图像的特征
    #             f_clear = self.latent_model(self.batch_transform(self.denormalize_image(x[1])))
    #
    #             contrast_loss = self.ContrastLoss(f_dehaze, f_clear, f_hazy)
    #
    #             # reconstruction_loss = F.mse_loss(x_dehaze, x[1])
    #             # consistency_loss = reconstruction_loss + 0.1 * contrast_loss
    #             consistency_loss = contrast_loss
    #
    #     else:
    #         if self.adap_padding:
    #             x = self.adap_padding(x)
    #             feat = self.dehaze_module(x)
    #             K, B = torch.split(feat, (1, 3), dim=1)
    #             K = self.adap_padding(K)
    #             B = self.adap_padding(B)
    #
    #             x_dehaze = K * x - B + x
    #
    #             consistency_loss = 0
    #
    #     # # ✅ 反归一化 AOD-Net 去雾后的图像
    #     # def denormalize_image(tensor):
    #     #     mean = torch.tensor([123.675, 116.28, 103.53], device=tensor.device).view(1, 3, 1, 1)
    #     #     std = torch.tensor([58.395, 57.12, 57.375], device=tensor.device).view(1, 3, 1, 1)
    #     #     tensor = tensor * std + mean  # 反归一化
    #     #     tensor = torch.clamp(tensor, 0, 255)  # 限制数值范围
    #     #     return tensor
    #     #
    #     # # ✅ 可视化 AOD-Net 输出
    #     # def visualize_tensor(tensor, title="Dehazed Image"):
    #     #     tensor = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    #     #     plt.figure(figsize=(15, 15))
    #     #     plt.imshow(tensor)
    #     #     plt.axis('off')
    #     #     plt.title(title)
    #     #     # plt.show()
    #     #     plt.savefig('dehazed.png')
    #     #
    #     # # ✅ 使用 OpenCV 保存去雾图像
    #     # def save_tensor_as_image(tensor, save_dir="/data/qinhui/codes/mmdetection/mydehaze_mlcp_dehaze", file_prefix="000602"):
    #     #     """
    #     #     将去雾后的 tensor 转换为 OpenCV 格式并保存
    #     #     :param tensor: 去雾后的图像 tensor
    #     #     :param save_dir: 保存的文件夹
    #     #     :param file_prefix: 文件名前缀
    #     #     """
    #     #     os.makedirs(save_dir, exist_ok=True)  # 确保保存目录存在
    #     #
    #     #     # 处理 Tensor
    #     #     tensor = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    #     #     tensor = np.clip(tensor, 0, 255).astype(np.uint8)  # 归一化到 [0, 255]
    #     #
    #     #     # OpenCV 需要 BGR 格式，转换 RGB -> BGR
    #     #     tensor = cv2.cvtColor(tensor, cv2.COLOR_RGB2BGR)
    #     #
    #     #     # 生成唯一的文件名
    #     #     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    #     #     save_path = os.path.join(save_dir, f"{file_prefix}_{timestamp}.jpg")
    #     #
    #     #     # 保存图像
    #     #     cv2.imwrite(save_path, tensor)
    #     #
    #     # # 进行反归一化
    #     # dehazed_img = denormalize_image(x_dehaze)
    #     # # visualize_tensor(dehazed_img)  # 显示去雾图像
    #     # # 使用 OpenCV 保存去雾后的图像
    #     # save_tensor_as_image(dehazed_img)
    #     #
    #     # # 利用Swin-tiny中间特征作为latent space，构造对比感知损失
    #     #
    #     # # perceptual_loss_fn = MultiScalePerceptualLoss(
    #     # #     vit_model_name='google/vit-base-patch16-224-in21k',
    #     # #     use_layers=[0, 3, 6],  # 使用多尺度特征
    #     # #     loss_type='mse'  # 损失类型
    #     # # )
    #     # #
    #     # # perceptual_loss = perceptual_loss_fn(x_dehaze, x.detach())
    #     #
    #     x_dehaze = self.projection(x_dehaze)
    #
    #     out_size = (x_dehaze.shape[2], x_dehaze.shape[3])
    #     x_dehaze = x_dehaze.flatten(2).transpose(1, 2)
    #     if self.norm is not None:
    #         x_dehaze = self.norm(x_dehaze)
    #     return x_dehaze, out_size, consistency_loss

    # def ContrastLoss(self, a, p, n, mode='l1'):
    #     if mode == "l1":
    #         d_ap = self.l1(a, p.detach())
    #         d_an = self.l1(a, n.detach())
    #     elif mode == 'l2':
    #         d_ap = nn.MSELoss(a, p.detach())
    #         d_an = nn.MSELoss(a, n.detach())
    #     elif mode == 'kl':
    #         pass
    #
    #     contrast_loss = d_ap / (d_an + 1e-7)
    #
    #     return contrast_loss

    def ContrastLoss(self, a, p, n, mode='cs'):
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

    def denormalize_image(self, x):
        mean = torch.tensor([123.675, 116.28, 103.53], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([58.395, 57.12, 57.375], device=x.device).view(1, 3, 1, 1)
        x = x * std + mean  # 反归一化
        x = torch.clamp(x, 0, 255) / 255  # 限制数值范围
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


class Patch_BADehaze_Embed(BaseModule):
    """Image to Patch Embedding.

    We use a conv layer to implement PatchEmbed.

    Args:
        in_channels (int): The num of input channels. Default: 3
        embed_dims (int): The dimensions of embedding. Default: 768
        conv_type (str): The config dict for embedding
            conv layer type selection. Default: "Conv2d.
        kernel_size (int): The kernel_size of embedding conv. Default: 16.
        stride (int): The slide stride of embedding conv.
            Default: None (Would be set as `kernel_size`).
        padding (int | tuple | string ): The padding length of
            embedding conv. When it is a string, it means the mode
            of adaptive padding, support "same" and "corner" now.
            Default: "corner".
        dilation (int): The dilation rate of embedding conv. Default: 1.
        bias (bool): Bias of embed conv. Default: True.
        norm_cfg (dict, optional): Config dict for normalization layer.
            Default: None.
        input_size (int | tuple | None): The size of input, which will be
            used to calculate the out size. Only work when `dynamic_size`
            is False. Default: None.
        init_cfg (`mmengine.ConfigDict`, optional): The Config for
            initialization. Default: None.
    """

    def __init__(self,
                 in_channels: int = 3,
                 embed_dims: int = 768,
                 conv_type: str = 'Conv2d',
                 kernel_size: int = 16,
                 stride: int = 16,
                 padding: Union[int, tuple, str] = 'corner',
                 dilation: int = 1,
                 bias: bool = True,
                 norm_cfg: OptConfigType = None,
                 input_size: Union[int, tuple] = None,
                 init_cfg: OptConfigType = None) -> None:
        super(Patch_BADehaze_Embed, self).__init__(init_cfg=init_cfg)

        self.embed_dims = embed_dims
        if stride is None:
            stride = kernel_size

        kernel_size = to_2tuple(kernel_size)
        stride = to_2tuple(stride)
        dilation = to_2tuple(dilation)

        if isinstance(padding, str):
            self.adap_padding = AdaptivePadding(
                kernel_size=kernel_size,
                stride=stride,
                dilation=dilation,
                padding=padding)
            # disable the padding of conv
            padding = 0
        else:
            self.adap_padding = None
        padding = to_2tuple(padding)

        self.projection = build_conv_layer(
            dict(type=conv_type),
            in_channels=in_channels,
            out_channels=embed_dims,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias)

        # Predict K(x)=1/t(x)-1 and B(x)=-(1/t(x)-1)A according to soft constraint from DehazeFormer
        # self.scat_pred = build_conv_layer(
        #     dict(type=conv_type),
        #     in_channels=embed_dims,
        #     out_channels=4,
        #     kernel_size=3,
        #     stride=1,
        #     padding=1)
        # self.scat_pred = nn.Sequential(
        #     nn.Conv2d(3, 96, kernel_size=3, padding=1, padding_mode='reflect'),
        #     nn.Conv2d(96, 4, kernel_size=3, padding=1, padding_mode='reflect'))

        # self.ds_scat_pred = nn.Sequential(
        #     nn.MaxPool2d(kernel_size=kernel_size, stride=stride),
        #     nn.Conv2d(3, 4, kernel_size=3, padding=1, padding_mode='reflect'))

        self.aod_net = AODNet()

        if norm_cfg is not None:
            self.norm = build_norm_layer(norm_cfg, embed_dims)[1]
        else:
            self.norm = None

        if input_size:
            input_size = to_2tuple(input_size)
            # `init_out_size` would be used outside to
            # calculate the num_patches
            # when `use_abs_pos_embed` outside
            self.init_input_size = input_size
            if self.adap_padding:
                pad_h, pad_w = self.adap_padding.get_pad_shape(input_size)
                input_h, input_w = input_size
                input_h = input_h + pad_h
                input_w = input_w + pad_w
                input_size = (input_h, input_w)

            # https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
            h_out = (input_size[0] + 2 * padding[0] - dilation[0] *
                     (kernel_size[0] - 1) - 1) // stride[0] + 1
            w_out = (input_size[1] + 2 * padding[1] - dilation[1] *
                     (kernel_size[1] - 1) - 1) // stride[1] + 1
            self.init_out_size = (h_out, w_out)
        else:
            self.init_input_size = None
            self.init_out_size = None

    # aod-net + reconstruction loss
    # def forward(self, x: Tensor) -> Tuple[Tensor, Tuple[int]]:
    #     """
    #     Args:
    #         x (Tensor): Has shape (B, C, H, W). In most case, C is 3.
    #
    #     Returns:
    #         tuple: Contains merged results and its spatial shape.
    #
    #             - x (Tensor): Has shape (B, out_h * out_w, embed_dims)
    #             - out_size (tuple[int]): Spatial shape of x, arrange as
    #                 (out_h, out_w).
    #     """
    #
    #     # no extra clear image
    #     # if self.adap_padding:
    #     #     x = self.adap_padding(x)
    #
    #     # scat_params = self.scat_pred(x)
    #     # K, B = torch.split(scat_params, (1, 3), dim=1)
    #     # x = K * x + B + x
    #
    #     # ds_scat_params = self.ds_scat_pred(x)
    #     # scat_params = F.interpolate(ds_scat_params, size=(x.size(2), x.size(3)), mode='bilinear', align_corners=False)
    #     # K, B = torch.split(scat_params, (1, 3), dim=1)
    #     # x = K * x + B + x
    #
    #     # paired hazy and clear images
    #     if x.dim() == 5:
    #         if self.adap_padding:
    #             # shifted_x_hazy = torch.roll(x[0], shifts=(1, 1), dims=(3, 2))
    #             x = [self.adap_padding(x[i]) for i in range(x.shape[0])]
    #             x_dehaze = self.aod_net(x[0])
    #         #     x_dehaze = x[0]
    #         #     reconstruction_loss = F.mse_loss(x_dehaze, x[1])
    #             consistency_loss = F.mse_loss(x_dehaze, x[1])
    #
    #             # shifted_x_dehaze = torch.roll(x_dehaze, shifts=(1, 1), dims=(3, 2))
    #             # shifted_x_clear = torch.roll(x[1], shifts=(1, 1), dims=(3, 2))
    #             # consistency_total = []
    #             # for b in range(x_dehaze.size(0)):  # 针对每张图像单独计算
    #             #     x_dehaze_crop = x_dehaze[b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
    #             #     shifted_x_dehaze_crop = shifted_x_dehaze[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)
    #             #     x_clear_crop = x[1][b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
    #             #     shifted_x_clear_crop = shifted_x_clear[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)
    #             #     x_hazy_crop = x[0][b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
    #             #     shifted_x_hazy_crop = shifted_x_hazy[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)
    #             #
    #             #     # 将特征展平为 (C, H*W)
    #             #     x_dehaze_crop_flat = x_dehaze_crop.contiguous().view(x_dehaze_crop.size(0), -1)
    #             #     shifted_x_dehaze_crop_flat = shifted_x_dehaze_crop.contiguous().view(shifted_x_dehaze_crop.size(0), -1)
    #             #     x_clear_crop_flat = x_clear_crop.contiguous().view(x_clear_crop.size(0), -1)
    #             #     shifted_x_clear_crop_flat = shifted_x_clear_crop.contiguous().view(shifted_x_clear_crop.size(0), -1)
    #             #     x_hazy_crop_flat = x_hazy_crop.contiguous().view(x_hazy_crop.size(0), -1)
    #             #     shifted_x_hazy_crop_flat = shifted_x_hazy_crop.contiguous().view(shifted_x_hazy_crop.size(0),
    #             #                                                                          -1)
    #             #
    #             #     # 计算余弦相似度并取均值
    #             #     similarity_dehaze = (F.cosine_similarity(x_dehaze_crop_flat, shifted_x_dehaze_crop_flat, dim=1).mean() +
    #             #                   F.cosine_similarity(x_dehaze_crop_flat, shifted_x_dehaze_crop_flat, dim=0).mean()) / 2
    #             #     similarity_clear = (F.cosine_similarity(x_clear_crop_flat, shifted_x_clear_crop_flat, dim=1).mean() +
    #             #                   F.cosine_similarity(x_clear_crop_flat, shifted_x_clear_crop_flat, dim=0).mean()) / 2
    #             #     similarity_hazy = (F.cosine_similarity(x_hazy_crop_flat, shifted_x_hazy_crop_flat, dim=1).mean() +
    #             #                   F.cosine_similarity(x_hazy_crop_flat, shifted_x_hazy_crop_flat, dim=0).mean()) / 2
    #             #
    #             #     # with open("dehaze_similarities_0.14_decay976.txt", "a") as sim_file:
    #             #     #     sim_file.write(f"{similarity.item()}\n")
    #             #
    #             #     d_ap = F.l1_loss(similarity_dehaze, similarity_clear.detach())
    #             #     # d_an = F.l1_loss(similarity_hazy.detach(), similarity_dehaze)
    #             #     # contrastive_consistency = d_ap / (d_an + 1e-7)
    #             #     contrastive_consistency = d_ap
    #             #
    #             #
    #             #     # 幅值损失
    #             #     # magnitude_diff = torch.abs(original_flat.norm(dim=1) - shifted_flat.norm(dim=1)).mean()
    #             #     # consistency_per_img += 0.1 * magnitude_diff
    #             #
    #             #     consistency_total.append(contrastive_consistency)
    #             #
    #             # consistency_loss = reconstruction_loss + 1 * torch.stack(consistency_total).mean()
    #     else:
    #         if self.adap_padding:
    #             x = self.adap_padding(x)
    #             x_dehaze = self.aod_net(x)
    #             consistency_loss = None
    #
    #     # consistency_loss = F.mse_loss(x_dehaze, x[1])
    #     # consistency_loss = None
    #
    #     # similarity loss by shifting dehazed img
    #     #
    #     # shifted_features = torch.roll(x_dehaze, shifts=(1, 1), dims=(3, 2))
    #     #
    #     # consistency_total = []
    #     # for b in range(x_dehaze.size(0)):  # 针对每张图像单独计算
    #     #     original = x_dehaze[b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
    #     #     shifted = shifted_features[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)
    #     #
    #     #     # 将特征展平为 (C, H*W)
    #     #     original_flat = 255 * original.contiguous().view(original.size(0), -1)
    #     #     shifted_flat = 255 * shifted.contiguous().view(shifted.size(0), -1)
    #     #
    #     #     # 计算余弦相似度并取均值
    #     #     similarity = - torch.log(1 - (F.cosine_similarity(original_flat, shifted_flat, dim=1).mean() +
    #     #                   F.cosine_similarity(original_flat, shifted_flat, dim=0).mean()) / 2 + 1e-6)
    #     #
    #     #     # similarity = F.cosine_similarity(original_flat, shifted_flat, dim=1).mean()
    #     #
    #     #     loss_calculator = SimilarityLoss()
    #     #     consistency_per_img = loss_calculator(similarity)
    #     #
    #     #     consistency_total.append(consistency_per_img)
    #     #
    #     # consistency_loss = torch.stack(consistency_total).mean()
    #
    #
    #     # 利用ViT中间特征作为latent space，构造感知损失
    #
    #     # perceptual_loss_fn = MultiScalePerceptualLoss(
    #     #     vit_model_name='google/vit-base-patch16-224-in21k',
    #     #     use_layers=[0, 3, 6],  # 使用多尺度特征
    #     #     loss_type='mse'  # 损失类型
    #     # )
    #     #
    #     # perceptual_loss = perceptual_loss_fn(x_dehaze, x.detach())
    #
    #     x_dehaze = self.projection(x_dehaze)
    #
    #     out_size = (x_dehaze.shape[2], x_dehaze.shape[3])
    #     x_dehaze = x_dehaze.flatten(2).transpose(1, 2)
    #     if self.norm is not None:
    #         x_dehaze = self.norm(x_dehaze)
    #     return x_dehaze, out_size, consistency_loss


    # aod-net + contrastive perceptual loss
    def forward(self, x: Tensor) -> Tuple[Tensor, Tuple[int]]:
        """
        Args:
            x (Tensor): Has shape (B, C, H, W). In most case, C is 3.

        Returns:
            tuple: Contains merged results and its spatial shape.

                - x (Tensor): Has shape (B, out_h * out_w, embed_dims)
                - out_size (tuple[int]): Spatial shape of x, arrange as
                    (out_h, out_w).
        """

        # paired hazy and clear images:x[0] is hazy and x[1] is the paired clear only during training
        if x.dim() == 5:
            if self.adap_padding:
                x = [self.adap_padding(x[i]) for i in range(x.shape[0])]
                x_dehaze = self.aod_net(x[0])
                x_dehaze = self.projection(x_dehaze)
                x_clear = self.projection(x[1])
                x_hazy = self.projection(x[0])

                out_size = (x_dehaze.shape[2], x_dehaze.shape[3])
                x_dehaze = x_dehaze.flatten(2).transpose(1, 2)
                x_clear = x_clear.flatten(2).transpose(1, 2)
                x_hazy = x_hazy.flatten(2).transpose(1, 2)
                if self.norm is not None:
                    x_dehaze = self.norm(x_dehaze)
                    x_clear = self.norm(x_clear)
                    x_hazy = self.norm(x_hazy)
                return x_dehaze, x_clear, x_hazy, out_size
        else:
            if self.adap_padding:
                x = self.adap_padding(x)
                x_dehaze = self.aod_net(x)
                x_dehaze = self.projection(x_dehaze)

                out_size = (x_dehaze.shape[2], x_dehaze.shape[3])
                x_dehaze = x_dehaze.flatten(2).transpose(1, 2)
                if self.norm is not None:
                    x_dehaze = self.norm(x_dehaze)
                return x_dehaze, out_size

        # # ✅ 反归一化 AOD-Net 去雾后的图像
        # def denormalize_image(tensor):
        #     mean = torch.tensor([123.675, 116.28, 103.53], device=tensor.device).view(1, 3, 1, 1)
        #     std = torch.tensor([58.395, 57.12, 57.375], device=tensor.device).view(1, 3, 1, 1)
        #     tensor = tensor * std + mean  # 反归一化
        #     tensor = torch.clamp(tensor, 0, 255)  # 限制数值范围
        #     return tensor
        #
        # # ✅ 可视化 AOD-Net 输出
        # def visualize_tensor(tensor, title="Dehazed Image"):
        #     tensor = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        #     plt.figure(figsize=(15, 15))
        #     plt.imshow(tensor)
        #     plt.axis('off')
        #     plt.title(title)
        #     # plt.show()
        #     plt.savefig('dehazed.png')
        #
        # # ✅ 使用 OpenCV 保存去雾图像
        # def save_tensor_as_image(tensor, save_dir="/data/qinhui/codes/mmdetection/aod_cp_dehaze", file_prefix="000299"):
        #     """
        #     将去雾后的 tensor 转换为 OpenCV 格式并保存
        #     :param tensor: 去雾后的图像 tensor
        #     :param save_dir: 保存的文件夹
        #     :param file_prefix: 文件名前缀
        #     """
        #     os.makedirs(save_dir, exist_ok=True)  # 确保保存目录存在
        #
        #     # 处理 Tensor
        #     tensor = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        #     tensor = np.clip(tensor, 0, 255).astype(np.uint8)  # 归一化到 [0, 255]
        #
        #     # OpenCV 需要 BGR 格式，转换 RGB -> BGR
        #     tensor = cv2.cvtColor(tensor, cv2.COLOR_RGB2BGR)
        #
        #     # 生成唯一的文件名
        #     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        #     save_path = os.path.join(save_dir, f"{file_prefix}_{timestamp}.jpg")
        #
        #     # 保存图像
        #     cv2.imwrite(save_path, tensor)
        #
        # # 进行反归一化
        # dehazed_img = denormalize_image(x_dehaze)
        # # visualize_tensor(dehazed_img)  # 显示去雾图像
        # # 使用 OpenCV 保存去雾后的图像
        # save_tensor_as_image(dehazed_img)

        # 利用Swin-tiny中间特征作为latent space，构造对比感知损失


class PatchEmbed(BaseModule):
    """Image to Patch Embedding.

    We use a conv layer to implement PatchEmbed.

    Args:
        in_channels (int): The num of input channels. Default: 3
        embed_dims (int): The dimensions of embedding. Default: 768
        conv_type (str): The config dict for embedding
            conv layer type selection. Default: "Conv2d.
        kernel_size (int): The kernel_size of embedding conv. Default: 16.
        stride (int): The slide stride of embedding conv.
            Default: None (Would be set as `kernel_size`).
        padding (int | tuple | string ): The padding length of
            embedding conv. When it is a string, it means the mode
            of adaptive padding, support "same" and "corner" now.
            Default: "corner".
        dilation (int): The dilation rate of embedding conv. Default: 1.
        bias (bool): Bias of embed conv. Default: True.
        norm_cfg (dict, optional): Config dict for normalization layer.
            Default: None.
        input_size (int | tuple | None): The size of input, which will be
            used to calculate the out size. Only work when `dynamic_size`
            is False. Default: None.
        init_cfg (`mmengine.ConfigDict`, optional): The Config for
            initialization. Default: None.
    """

    def __init__(self,
                 in_channels: int = 3,
                 embed_dims: int = 768,
                 conv_type: str = 'Conv2d',
                 kernel_size: int = 16,
                 stride: int = 16,
                 padding: Union[int, tuple, str] = 'corner',
                 dilation: int = 1,
                 bias: bool = True,
                 norm_cfg: OptConfigType = None,
                 input_size: Union[int, tuple] = None,
                 init_cfg: OptConfigType = None) -> None:
        super(PatchEmbed, self).__init__(init_cfg=init_cfg)

        self.embed_dims = embed_dims
        if stride is None:
            stride = kernel_size

        kernel_size = to_2tuple(kernel_size)
        stride = to_2tuple(stride)
        dilation = to_2tuple(dilation)

        if isinstance(padding, str):
            self.adap_padding = AdaptivePadding(
                kernel_size=kernel_size,
                stride=stride,
                dilation=dilation,
                padding=padding)
            # disable the padding of conv
            padding = 0
        else:
            self.adap_padding = None
        padding = to_2tuple(padding)

        self.projection = build_conv_layer(
            dict(type=conv_type),
            in_channels=in_channels,
            out_channels=embed_dims,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=bias)

        if norm_cfg is not None:
            self.norm = build_norm_layer(norm_cfg, embed_dims)[1]
        else:
            self.norm = None

        if input_size:
            input_size = to_2tuple(input_size)
            # `init_out_size` would be used outside to
            # calculate the num_patches
            # when `use_abs_pos_embed` outside
            self.init_input_size = input_size
            if self.adap_padding:
                pad_h, pad_w = self.adap_padding.get_pad_shape(input_size)
                input_h, input_w = input_size
                input_h = input_h + pad_h
                input_w = input_w + pad_w
                input_size = (input_h, input_w)

            # https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
            h_out = (input_size[0] + 2 * padding[0] - dilation[0] *
                     (kernel_size[0] - 1) - 1) // stride[0] + 1
            w_out = (input_size[1] + 2 * padding[1] - dilation[1] *
                     (kernel_size[1] - 1) - 1) // stride[1] + 1
            self.init_out_size = (h_out, w_out)
        else:
            self.init_input_size = None
            self.init_out_size = None

    def forward(self, x: Tensor) -> Tuple[Tensor, Tuple[int]]:
        """
        Args:
            x (Tensor): Has shape (B, C, H, W). In most case, C is 3.

        Returns:
            tuple: Contains merged results and its spatial shape.

                - x (Tensor): Has shape (B, out_h * out_w, embed_dims)
                - out_size (tuple[int]): Spatial shape of x, arrange as
                    (out_h, out_w).
        """

        if self.adap_padding:
            x = self.adap_padding(x)

        x = self.projection(x)
        out_size = (x.shape[2], x.shape[3])
        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x, out_size


class PatchMerging(BaseModule):
    """Merge patch feature map.

    This layer groups feature map by kernel_size, and applies norm and linear
    layers to the grouped feature map. Our implementation uses `nn.Unfold` to
    merge patch, which is about 25% faster than original implementation.
    Instead, we need to modify pretrained models for compatibility.

    Args:
        in_channels (int): The num of input channels.
            to gets fully covered by filter and stride you specified..
            Default: True.
        out_channels (int): The num of output channels.
        kernel_size (int | tuple, optional): the kernel size in the unfold
            layer. Defaults to 2.
        stride (int | tuple, optional): the stride of the sliding blocks in the
            unfold layer. Default: None. (Would be set as `kernel_size`)
        padding (int | tuple | string ): The padding length of
            embedding conv. When it is a string, it means the mode
            of adaptive padding, support "same" and "corner" now.
            Default: "corner".
        dilation (int | tuple, optional): dilation parameter in the unfold
            layer. Default: 1.
        bias (bool, optional): Whether to add bias in linear layer or not.
            Defaults: False.
        norm_cfg (dict, optional): Config dict for normalization layer.
            Default: dict(type='LN').
        init_cfg (dict, optional): The extra config for initialization.
            Default: None.
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: Optional[Union[int, tuple]] = 2,
                 stride: Optional[Union[int, tuple]] = None,
                 padding: Union[int, tuple, str] = 'corner',
                 dilation: Optional[Union[int, tuple]] = 1,
                 bias: Optional[bool] = False,
                 norm_cfg: OptConfigType = dict(type='LN'),
                 init_cfg: OptConfigType = None) -> None:
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        if stride:
            stride = stride
        else:
            stride = kernel_size

        kernel_size = to_2tuple(kernel_size)
        stride = to_2tuple(stride)
        dilation = to_2tuple(dilation)

        if isinstance(padding, str):
            self.adap_padding = AdaptivePadding(
                kernel_size=kernel_size,
                stride=stride,
                dilation=dilation,
                padding=padding)
            # disable the padding of unfold
            padding = 0
        else:
            self.adap_padding = None

        padding = to_2tuple(padding)
        self.sampler = nn.Unfold(
            kernel_size=kernel_size,
            dilation=dilation,
            padding=padding,
            stride=stride)

        sample_dim = kernel_size[0] * kernel_size[1] * in_channels  # 4*C

        if norm_cfg is not None:
            self.norm = build_norm_layer(norm_cfg, sample_dim)[1]
        else:
            self.norm = None

        self.reduction = nn.Linear(sample_dim, out_channels, bias=bias)  # 4*C ---> 2*C

    def forward(self, x: Tensor,
                input_size: Tuple[int]) -> Tuple[Tensor, Tuple[int]]:
        """
        Args:
            x (Tensor): Has shape (B, H*W, C_in).
            input_size (tuple[int]): The spatial shape of x, arrange as (H, W).
                Default: None.

        Returns:
            tuple: Contains merged results and its spatial shape.

                - x (Tensor): Has shape (B, Merged_H * Merged_W, C_out)
                - out_size (tuple[int]): Spatial shape of x, arrange as
                    (Merged_H, Merged_W).
        """
        B, L, C = x.shape
        assert isinstance(input_size, Sequence), f'Expect ' \
                                                 f'input_size is ' \
                                                 f'`Sequence` ' \
                                                 f'but get {input_size}'

        H, W = input_size
        assert L == H * W, 'input feature has wrong size'

        x = x.view(B, H, W, C).permute([0, 3, 1, 2])  # B, C, H, W
        # Use nn.Unfold to merge patch. About 25% faster than original method,
        # but need to modify pretrained model for compatibility

        if self.adap_padding:
            x = self.adap_padding(x)
            H, W = x.shape[-2:]

        x = self.sampler(x)
        # if kernel_size=2 and stride=2, x should has shape (B, 4*C, H/2*W/2)

        out_h = (H + 2 * self.sampler.padding[0] - self.sampler.dilation[0] *
                 (self.sampler.kernel_size[0] - 1) -
                 1) // self.sampler.stride[0] + 1
        out_w = (W + 2 * self.sampler.padding[1] - self.sampler.dilation[1] *
                 (self.sampler.kernel_size[1] - 1) -
                 1) // self.sampler.stride[1] + 1

        output_size = (out_h, out_w)
        x = x.transpose(1, 2)  # B, H/2*W/2, 4*C
        x = self.norm(x) if self.norm else x
        x = self.reduction(x)
        return x, output_size


class ConditionalAttention(BaseModule):
    """A wrapper of conditional attention, dropout and residual connection.

    Args:
        embed_dims (int): The embedding dimension.
        num_heads (int): Parallel attention heads.
        attn_drop (float): A Dropout layer on attn_output_weights.
            Default: 0.0.
        proj_drop: A Dropout layer after `nn.MultiheadAttention`.
            Default: 0.0.
        cross_attn (bool): Whether the attention module is for cross attention.
            Default: False
        keep_query_pos (bool): Whether to transform query_pos before cross
            attention.
            Default: False.
        batch_first (bool): When it is True, Key, Query and Value are shape of
            (batch, n, embed_dim), otherwise (n, batch, embed_dim).
             Default: True.
        init_cfg (obj:`mmcv.ConfigDict`): The Config for initialization.
            Default: None.
    """

    def __init__(self,
                 embed_dims: int,
                 num_heads: int,
                 attn_drop: float = 0.,
                 proj_drop: float = 0.,
                 cross_attn: bool = False,
                 keep_query_pos: bool = False,
                 batch_first: bool = True,
                 init_cfg: OptMultiConfig = None):
        super().__init__(init_cfg=init_cfg)

        assert batch_first is True, 'Set `batch_first`\
        to False is NOT supported in ConditionalAttention. \
        First dimension of all DETRs in mmdet is `batch`, \
        please set `batch_first` to True.'

        self.cross_attn = cross_attn
        self.keep_query_pos = keep_query_pos
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.attn_drop = Dropout(attn_drop)
        self.proj_drop = Dropout(proj_drop)

        self._init_layers()

    def _init_layers(self):
        """Initialize layers for qkv projection."""
        embed_dims = self.embed_dims
        self.qcontent_proj = Linear(embed_dims, embed_dims)
        self.qpos_proj = Linear(embed_dims, embed_dims)
        self.kcontent_proj = Linear(embed_dims, embed_dims)
        self.kpos_proj = Linear(embed_dims, embed_dims)
        self.v_proj = Linear(embed_dims, embed_dims)
        if self.cross_attn:
            self.qpos_sine_proj = Linear(embed_dims, embed_dims)
        self.out_proj = Linear(embed_dims, embed_dims)

        nn.init.constant_(self.out_proj.bias, 0.)

    def forward_attn(self,
                     query: Tensor,
                     key: Tensor,
                     value: Tensor,
                     attn_mask: Tensor = None,
                     key_padding_mask: Tensor = None) -> Tuple[Tensor]:
        """Forward process for `ConditionalAttention`.

        Args:
            query (Tensor): The input query with shape [bs, num_queries,
                embed_dims].
            key (Tensor): The key tensor with shape [bs, num_keys,
                embed_dims].
                If None, the `query` will be used. Defaults to None.
            value (Tensor): The value tensor with same shape as `key`.
                Same in `nn.MultiheadAttention.forward`. Defaults to None.
                If None, the `key` will be used.
            attn_mask (Tensor): ByteTensor mask with shape [num_queries,
                num_keys]. Same in `nn.MultiheadAttention.forward`.
                Defaults to None.
            key_padding_mask (Tensor): ByteTensor with shape [bs, num_keys].
                Defaults to None.
        Returns:
            Tuple[Tensor]: Attention outputs of shape :math:`(N, L, E)`,
            where :math:`N` is the batch size, :math:`L` is the target
            sequence length , and :math:`E` is the embedding dimension
            `embed_dim`. Attention weights per head of shape :math:`
            (num_heads, L, S)`. where :math:`N` is batch size, :math:`L`
            is target sequence length, and :math:`S` is the source sequence
            length.
        """
        assert key.size(1) == value.size(1), \
            f'{"key, value must have the same sequence length"}'
        assert query.size(0) == key.size(0) == value.size(0), \
            f'{"batch size must be equal for query, key, value"}'
        assert query.size(2) == key.size(2), \
            f'{"q_dims, k_dims must be equal"}'
        assert value.size(2) == self.embed_dims, \
            f'{"v_dims must be equal to embed_dims"}'

        bs, tgt_len, hidden_dims = query.size()
        _, src_len, _ = key.size()
        head_dims = hidden_dims // self.num_heads
        v_head_dims = self.embed_dims // self.num_heads
        assert head_dims * self.num_heads == hidden_dims, \
            f'{"hidden_dims must be divisible by num_heads"}'
        scaling = float(head_dims)**-0.5

        q = query * scaling
        k = key
        v = value

        if attn_mask is not None:
            assert attn_mask.dtype == torch.float32 or \
                   attn_mask.dtype == torch.float64 or \
                   attn_mask.dtype == torch.float16 or \
                   attn_mask.dtype == torch.uint8 or \
                   attn_mask.dtype == torch.bool, \
                   'Only float, byte, and bool types are supported for \
                    attn_mask'

            if attn_mask.dtype == torch.uint8:
                warnings.warn('Byte tensor for attn_mask is deprecated.\
                     Use bool tensor instead.')
                attn_mask = attn_mask.to(torch.bool)
            if attn_mask.dim() == 2:
                attn_mask = attn_mask.unsqueeze(0)
                if list(attn_mask.size()) != [1, query.size(1), key.size(1)]:
                    raise RuntimeError(
                        'The size of the 2D attn_mask is not correct.')
            elif attn_mask.dim() == 3:
                if list(attn_mask.size()) != [
                        bs * self.num_heads,
                        query.size(1),
                        key.size(1)
                ]:
                    raise RuntimeError(
                        'The size of the 3D attn_mask is not correct.')
            else:
                raise RuntimeError(
                    "attn_mask's dimension {} is not supported".format(
                        attn_mask.dim()))
        # attn_mask's dim is 3 now.

        if key_padding_mask is not None and key_padding_mask.dtype == int:
            key_padding_mask = key_padding_mask.to(torch.bool)

        q = q.contiguous().view(bs, tgt_len, self.num_heads,
                                head_dims).permute(0, 2, 1, 3).flatten(0, 1)
        if k is not None:
            k = k.contiguous().view(bs, src_len, self.num_heads,
                                    head_dims).permute(0, 2, 1,
                                                       3).flatten(0, 1)
        if v is not None:
            v = v.contiguous().view(bs, src_len, self.num_heads,
                                    v_head_dims).permute(0, 2, 1,
                                                         3).flatten(0, 1)

        if key_padding_mask is not None:
            assert key_padding_mask.size(0) == bs
            assert key_padding_mask.size(1) == src_len

        attn_output_weights = torch.bmm(q, k.transpose(1, 2))
        assert list(attn_output_weights.size()) == [
            bs * self.num_heads, tgt_len, src_len
        ]

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_output_weights.masked_fill_(attn_mask, float('-inf'))
            else:
                attn_output_weights += attn_mask

        if key_padding_mask is not None:
            attn_output_weights = attn_output_weights.view(
                bs, self.num_heads, tgt_len, src_len)
            attn_output_weights = attn_output_weights.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2),
                float('-inf'),
            )
            attn_output_weights = attn_output_weights.view(
                bs * self.num_heads, tgt_len, src_len)

        attn_output_weights = F.softmax(
            attn_output_weights -
            attn_output_weights.max(dim=-1, keepdim=True)[0],
            dim=-1)
        attn_output_weights = self.attn_drop(attn_output_weights)

        attn_output = torch.bmm(attn_output_weights, v)
        assert list(
            attn_output.size()) == [bs * self.num_heads, tgt_len, v_head_dims]
        attn_output = attn_output.view(bs, self.num_heads, tgt_len,
                                       v_head_dims).permute(0, 2, 1,
                                                            3).flatten(2)
        attn_output = self.out_proj(attn_output)

        # average attention weights over heads
        attn_output_weights = attn_output_weights.view(bs, self.num_heads,
                                                       tgt_len, src_len)
        return attn_output, attn_output_weights.sum(dim=1) / self.num_heads

    def forward(self,
                query: Tensor,
                key: Tensor,
                query_pos: Tensor = None,
                ref_sine_embed: Tensor = None,
                key_pos: Tensor = None,
                attn_mask: Tensor = None,
                key_padding_mask: Tensor = None,
                is_first: bool = False) -> Tensor:
        """Forward function for `ConditionalAttention`.
        Args:
            query (Tensor): The input query with shape [bs, num_queries,
                embed_dims].
            key (Tensor): The key tensor with shape [bs, num_keys,
                embed_dims].
                If None, the `query` will be used. Defaults to None.
            query_pos (Tensor): The positional encoding for query in self
                attention, with the same shape as `x`. If not None, it will
                be added to `x` before forward function.
                Defaults to None.
            query_sine_embed (Tensor): The positional encoding for query in
                cross attention, with the same shape as `x`. If not None, it
                will be added to `x` before forward function.
                Defaults to None.
            key_pos (Tensor): The positional encoding for `key`, with the
                same shape as `key`. Defaults to None. If not None, it will
                be added to `key` before forward function. If None, and
                `query_pos` has the same shape as `key`, then `query_pos`
                will be used for `key_pos`. Defaults to None.
            attn_mask (Tensor): ByteTensor mask with shape [num_queries,
                num_keys]. Same in `nn.MultiheadAttention.forward`.
                Defaults to None.
            key_padding_mask (Tensor): ByteTensor with shape [bs, num_keys].
                Defaults to None.
            is_first (bool): A indicator to tell whether the current layer
                is the first layer of the decoder.
                Defaults to False.
        Returns:
            Tensor: forwarded results with shape
            [bs, num_queries, embed_dims].
        """

        if self.cross_attn:
            q_content = self.qcontent_proj(query)
            k_content = self.kcontent_proj(key)
            v = self.v_proj(key)

            bs, nq, c = q_content.size()
            _, hw, _ = k_content.size()

            k_pos = self.kpos_proj(key_pos)
            if is_first or self.keep_query_pos:
                q_pos = self.qpos_proj(query_pos)
                q = q_content + q_pos
                k = k_content + k_pos
            else:
                q = q_content
                k = k_content
            q = q.view(bs, nq, self.num_heads, c // self.num_heads)
            query_sine_embed = self.qpos_sine_proj(ref_sine_embed)
            query_sine_embed = query_sine_embed.view(bs, nq, self.num_heads,
                                                     c // self.num_heads)
            q = torch.cat([q, query_sine_embed], dim=3).view(bs, nq, 2 * c)
            k = k.view(bs, hw, self.num_heads, c // self.num_heads)
            k_pos = k_pos.view(bs, hw, self.num_heads, c // self.num_heads)
            k = torch.cat([k, k_pos], dim=3).view(bs, hw, 2 * c)
            ca_output = self.forward_attn(
                query=q,
                key=k,
                value=v,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask)[0]
            query = query + self.proj_drop(ca_output)
        else:
            q_content = self.qcontent_proj(query)
            q_pos = self.qpos_proj(query_pos)
            k_content = self.kcontent_proj(query)
            k_pos = self.kpos_proj(query_pos)
            v = self.v_proj(query)
            q = q_content if q_pos is None else q_content + q_pos
            k = k_content if k_pos is None else k_content + k_pos
            sa_output = self.forward_attn(
                query=q,
                key=k,
                value=v,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask)[0]
            query = query + self.proj_drop(sa_output)

        return query


class MLP(BaseModule):
    """Very simple multi-layer perceptron (also called FFN) with relu. Mostly
    used in DETR series detectors.

    Args:
        input_dim (int): Feature dim of the input tensor.
        hidden_dim (int): Feature dim of the hidden layer.
        output_dim (int): Feature dim of the output tensor.
        num_layers (int): Number of FFN layers. As the last
            layer of MLP only contains FFN (Linear).
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 num_layers: int) -> None:
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = ModuleList(
            Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x: Tensor) -> Tensor:
        """Forward function of MLP.

        Args:
            x (Tensor): The input feature, has shape
                (num_queries, bs, input_dim).
        Returns:
            Tensor: The output feature, has shape
                (num_queries, bs, output_dim).
        """
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


@MODELS.register_module()
class DynamicConv(BaseModule):
    """Implements Dynamic Convolution.

    This module generate parameters for each sample and
    use bmm to implement 1*1 convolution. Code is modified
    from the `official github repo <https://github.com/PeizeSun/
    SparseR-CNN/blob/main/projects/SparseRCNN/sparsercnn/head.py#L258>`_ .

    Args:
        in_channels (int): The input feature channel.
            Defaults to 256.
        feat_channels (int): The inner feature channel.
            Defaults to 64.
        out_channels (int, optional): The output feature channel.
            When not specified, it will be set to `in_channels`
            by default
        input_feat_shape (int): The shape of input feature.
            Defaults to 7.
        with_proj (bool): Project two-dimentional feature to
            one-dimentional feature. Default to True.
        act_cfg (dict): The activation config for DynamicConv.
        norm_cfg (dict): Config dict for normalization layer. Default
            layer normalization.
        init_cfg (obj:`mmengine.ConfigDict`): The Config for initialization.
            Default: None.
    """

    def __init__(self,
                 in_channels: int = 256,
                 feat_channels: int = 64,
                 out_channels: Optional[int] = None,
                 input_feat_shape: int = 7,
                 with_proj: bool = True,
                 act_cfg: OptConfigType = dict(type='ReLU', inplace=True),
                 norm_cfg: OptConfigType = dict(type='LN'),
                 init_cfg: OptConfigType = None) -> None:
        super(DynamicConv, self).__init__(init_cfg)
        self.in_channels = in_channels
        self.feat_channels = feat_channels
        self.out_channels_raw = out_channels
        self.input_feat_shape = input_feat_shape
        self.with_proj = with_proj
        self.act_cfg = act_cfg
        self.norm_cfg = norm_cfg
        self.out_channels = out_channels if out_channels else in_channels

        self.num_params_in = self.in_channels * self.feat_channels
        self.num_params_out = self.out_channels * self.feat_channels
        self.dynamic_layer = nn.Linear(
            self.in_channels, self.num_params_in + self.num_params_out)

        self.norm_in = build_norm_layer(norm_cfg, self.feat_channels)[1]
        self.norm_out = build_norm_layer(norm_cfg, self.out_channels)[1]

        self.activation = build_activation_layer(act_cfg)

        num_output = self.out_channels * input_feat_shape**2
        if self.with_proj:
            self.fc_layer = nn.Linear(num_output, self.out_channels)
            self.fc_norm = build_norm_layer(norm_cfg, self.out_channels)[1]

    def forward(self, param_feature: Tensor, input_feature: Tensor) -> Tensor:
        """Forward function for `DynamicConv`.

        Args:
            param_feature (Tensor): The feature can be used
                to generate the parameter, has shape
                (num_all_proposals, in_channels).
            input_feature (Tensor): Feature that
                interact with parameters, has shape
                (num_all_proposals, in_channels, H, W).

        Returns:
            Tensor: The output feature has shape
            (num_all_proposals, out_channels).
        """
        input_feature = input_feature.flatten(2).permute(2, 0, 1)

        input_feature = input_feature.permute(1, 0, 2)
        parameters = self.dynamic_layer(param_feature)

        param_in = parameters[:, :self.num_params_in].view(
            -1, self.in_channels, self.feat_channels)
        param_out = parameters[:, -self.num_params_out:].view(
            -1, self.feat_channels, self.out_channels)

        # input_feature has shape (num_all_proposals, H*W, in_channels)
        # param_in has shape (num_all_proposals, in_channels, feat_channels)
        # feature has shape (num_all_proposals, H*W, feat_channels)
        features = torch.bmm(input_feature, param_in)
        features = self.norm_in(features)
        features = self.activation(features)

        # param_out has shape (batch_size, feat_channels, out_channels)
        features = torch.bmm(features, param_out)
        features = self.norm_out(features)
        features = self.activation(features)

        if self.with_proj:
            features = features.flatten(1)
            features = self.fc_layer(features)
            features = self.fc_norm(features)
            features = self.activation(features)

        return features


def get_text_sine_pos_embed(
    pos_tensor: torch.Tensor,
    num_pos_feats: int = 128,
    temperature: int = 10000,
    exchange_xy: bool = True,
):
    """generate sine position embedding from a position tensor
    Args:
        pos_tensor (torch.Tensor): shape: [..., n].
        num_pos_feats (int): projected shape for each float in the tensor.
        temperature (int): temperature in the sine/cosine function.
        exchange_xy (bool, optional): exchange pos x and pos y. For example,
            input tensor is [x,y], the results will be [pos(y), pos(x)].
            Defaults to True.
    Returns:
        pos_embed (torch.Tensor): shape: [..., n*num_pos_feats].
    """
    scale = 2 * math.pi
    dim_t = torch.arange(
        num_pos_feats, dtype=torch.float32, device=pos_tensor.device)
    dim_t = temperature**(2 * torch.div(dim_t, 2, rounding_mode='floor') /
                          num_pos_feats)

    def sine_func(x: torch.Tensor):
        sin_x = x * scale / dim_t
        sin_x = torch.stack((sin_x[..., 0::2].sin(), sin_x[..., 1::2].cos()),
                            dim=3).flatten(2)
        return sin_x

    pos_res = [
        sine_func(x)
        for x in pos_tensor.split([1] * pos_tensor.shape[-1], dim=-1)
    ]
    if exchange_xy:
        pos_res[0], pos_res[1] = pos_res[1], pos_res[0]
    pos_res = torch.cat(pos_res, dim=-1)
    return pos_res
