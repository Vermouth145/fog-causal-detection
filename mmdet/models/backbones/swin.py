# Copyright (c) OpenMMLab. All rights reserved.
import warnings
from collections import OrderedDict
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks.transformer import FFN, build_dropout
from mmengine.logging import MMLogger
from mmengine.model import BaseModule, ModuleList
from mmengine.model.weight_init import (constant_init, trunc_normal_,
                                        trunc_normal_init)
from mmengine.runner.checkpoint import CheckpointLoader
from mmengine.utils import to_2tuple
from mmengine import MessageHub
import numpy as np

from mmdet.registry import MODELS
from ..layers import PatchEmbed, PatchMerging, Patch_Dehaze_Embed


# class MultiScaleGlobalAttentionModule(nn.Module):
#     def __init__(self, embed_dim, output_channels=4):
#         super(MultiScaleGlobalAttentionModule, self).__init__()
#
#         # 多尺度卷积提取局部特征
#         self.conv1 = nn.Conv1d(embed_dim, embed_dim // 2, kernel_size=3, stride=1, padding=1)
#         self.conv2 = nn.Conv1d(embed_dim, embed_dim // 2, kernel_size=5, stride=1, padding=2)
#         self.conv3 = nn.Conv1d(embed_dim, embed_dim // 2, kernel_size=7, stride=1, padding=3)
#
#         # 全局窗口相关性计算
#         self.global_attention = nn.MultiheadAttention(embed_dim=embed_dim // 2, num_heads=4, batch_first=True)
#
#         # 融合后特征的反卷积
#         self.deconv = nn.ConvTranspose1d(embed_dim // 2, output_channels, kernel_size=3, stride=1, padding=1)
#
#     def forward(self, x):
#         """
#         输入: x (num_windows, window_size, input_channels)
#         输出: y (num_windows, window_size, output_channels)
#         """
#
#         # Step 1: 多尺度卷积
#         x = x.permute(0, 2, 1)  # 转换为 (num_windows, input_channels, window_size)
#         local1 = F.relu(self.conv1(x))  # (num_windows, embed_dim, window_size)
#         local2 = F.relu(self.conv2(x))  # (num_windows, embed_dim, window_size)
#         local3 = F.relu(self.conv3(x))  # (num_windows, embed_dim, window_size)
#
#         # 多尺度特征融合
#         local_features = local1 + local2 + local3  # (num_windows, embed_dim, window_size)
#
#         # Step 2: 计算窗口之间的全局特征
#         global_features, _ = self.global_attention(
#             local_features.permute(0, 2, 1),  # 转为 (num_windows, window_size, embed_dim)
#             local_features.permute(0, 2, 1),
#             local_features.permute(0, 2, 1)
#         )  # 输出 (num_windows, window_size, embed_dim)
#
#         # Step 3: 融合局部和全局特征
#         fused_features = local_features.permute(0, 2, 1) + global_features  # (num_windows, window_size, embed_dim)
#
#         # Step 4: 反卷积还原维度
#         fused_features = fused_features.permute(0, 2, 1)  # 转回 (num_windows, embed_dim, window_size)
#         output = self.deconv(fused_features)  # (num_windows, output_channels, window_size)
#
#         return output.permute(0, 2, 1)  # 输出 (num_windows, window_size, output_channels)


import torch
import torch.nn as nn

class MultiBranchFeatureExtractor3(nn.Module):
    def __init__(self, embed_dims):
        super(MultiBranchFeatureExtractor3, self).__init__()

        # 分支1：多尺度感受野特征提取
        self.conv1 = nn.Conv1d(embed_dims, embed_dims // 8, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(embed_dims, embed_dims // 8, kernel_size=5, stride=1, padding=2)
        self.conv3 = nn.Conv1d(embed_dims, embed_dims // 8, kernel_size=7, stride=1, padding=3)

        # 降维卷积：将 embed_dims 从原始的 96 降到 1
        # self.down_conv = nn.Conv1d(embed_dims // 8, 1, kernel_size=1, stride=1, padding=0)
        self.down_conv = nn.Sequential(
            nn.Conv1d(embed_dims // 8 * 3, embed_dims // 16, kernel_size=1),
            nn.Sigmoid(),
            nn.Conv1d(embed_dims // 16, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # 分支2：结合平均池化与最大池化估计大气光 A
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        # 用 1x1 卷积整合平均池化与最大池化结果
        self.combine_pool = nn.Sequential(
            nn.Conv1d(2, 1, kernel_size=1),  # 将通道从 2 压缩为 1
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Args:
            x (tensor): 输入特征图，形状为 (B, num_windows, window_size, embed_dims)

        Returns:
            branch1_out (tensor): 分支1输出，形状为 (B, num_windows, window_size, 1)
            branch2_out (tensor): 分支2输出，形状为 (B, num_windows, embed_dims, 1)
        """

        B, num_windows, window_size, embed_dims = x.shape

        # 分支1 - 多尺度感受野特征提取（逐 batch 处理）
        branch1_out_list = []
        branch2_out_list = []

        for b in range(B):
            # 当前 batch 的特征 (num_windows, window_size, embed_dims)
            x_batch = x[b]  # 提取单个 batch 的特征，形状为 (num_windows, window_size, embed_dims)

            # 分支1：卷积提取多尺度特征
            x1 = x_batch.permute(0, 2, 1)  # 转换为 (num_windows, embed_dims, window_size)
            conv_out1 = self.conv1(x1)
            conv_out2 = self.conv2(x1)
            conv_out3 = self.conv3(x1)
            branch1_out = torch.cat([conv_out1, conv_out2, conv_out3], dim=1)  # 合并多尺度特征

            # 降维
            branch1_out = self.down_conv(branch1_out)  # 输出形状为 (num_windows, 1, window_size)
            branch1_out = branch1_out.permute(0, 2, 1)  # 转换为 (num_winis_ipu = {bool} Falsedows, window_size, 1)
            branch1_out_list.append(branch1_out)

            # 分支2：自适应池化
            x2 = x_batch.permute(0, 2, 1)  # 转换为 (num_windows, embed_dims, window_size)
            branch2_out_avg = self.avg_pool(x2)  # (num_windows, embed_dims, 1)
            branch2_out_max = self.max_pool(x2)  # (num_windows, embed_dims, 1)
            pool_combined = torch.cat([branch2_out_avg, branch2_out_max], dim=2).permute(0, 2, 1)
            branch2_out = self.combine_pool(pool_combined)  # (num_windows, 1, embed_dims)
            branch2_out_list.append(branch2_out)

        # 拼接所有 batch 的输出
        branch1_out = torch.stack(branch1_out_list, dim=0)  # 形状为 (B, num_windows, window_size, 1)
        branch2_out = torch.stack(branch2_out_list, dim=0)  # 形状为 (B, num_windows, 1, embed_dims)

        return branch1_out, branch2_out


class MultiBranchFeatureExtractor4(nn.Module):
    def __init__(self, embed_dims):
        super(MultiBranchFeatureExtractor4, self).__init__()

        # 分支1：多尺度感受野特征提取
        self.conv0 = nn.Conv1d(embed_dims, embed_dims // 8, kernel_size=1, stride=1, padding=0)
        self.conv1 = nn.Conv1d(embed_dims, embed_dims // 8, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(embed_dims, embed_dims // 8, kernel_size=5, stride=1, padding=2)
        self.conv3 = nn.Conv1d(embed_dims, embed_dims // 8, kernel_size=7, stride=1, padding=3)

        # 降维卷积：将 embed_dims 从原始的 96 降到 1
        # self.down_conv = nn.Conv1d(embed_dims // 8, 1, kernel_size=1, stride=1, padding=0)
        self.down_conv = nn.Sequential(
            nn.Conv1d(embed_dims // 8 * 4, embed_dims // 16, kernel_size=1),
            nn.Sigmoid(),
            nn.Conv1d(embed_dims // 16, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # 分支2：结合平均池化与最大池化估计大气光 A
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        # 用 1x1 卷积整合平均池化与最大池化结果
        self.combine_pool = nn.Sequential(
            nn.Conv1d(2, 1, kernel_size=1),  # 将通道从 2 压缩为 1
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Args:
            x (tensor): 输入特征图，形状为 (B, num_windows, window_size, embed_dims)

        Returns:
            branch1_out (tensor): 分支1输出，形状为 (B, num_windows, window_size, 1)
            branch2_out (tensor): 分支2输出，形状为 (B, num_windows, embed_dims, 1)
        """

        B, num_windows, window_size, embed_dims = x.shape

        # 分支1 - 多尺度感受野特征提取（逐 batch 处理）
        branch1_out_list = []
        branch2_out_list = []

        for b in range(B):
            # 当前 batch 的特征 (num_windows, window_size, embed_dims)
            x_batch = x[b]  # 提取单个 batch 的特征，形状为 (num_windows, window_size, embed_dims)

            # 分支1：卷积提取多尺度特征
            x1 = x_batch.permute(0, 2, 1)  # 转换为 (num_windows, embed_dims, window_size)
            conv_out0 = self.conv0(x1)
            conv_out1 = self.conv1(x1)
            conv_out2 = self.conv2(x1)
            conv_out3 = self.conv3(x1)
            branch1_out = torch.cat([conv_out0, conv_out1, conv_out2, conv_out3], dim=1)  # 合并多尺度特征

            # 降维
            branch1_out = self.down_conv(branch1_out)  # 输出形状为 (num_windows, 1, window_size)
            branch1_out = branch1_out.permute(0, 2, 1)  # 转换为 (num_winis_ipu = {bool} Falsedows, window_size, 1)
            branch1_out_list.append(branch1_out)

            # 分支2：自适应池化
            x2 = x_batch.permute(0, 2, 1)  # 转换为 (num_windows, embed_dims, window_size)
            branch2_out_avg = self.avg_pool(x2)  # (num_windows, embed_dims, 1)
            branch2_out_max = self.max_pool(x2)  # (num_windows, embed_dims, 1)
            pool_combined = torch.cat([branch2_out_avg, branch2_out_max], dim=2).permute(0, 2, 1)
            branch2_out = self.combine_pool(pool_combined)  # (num_windows, 1, embed_dims)
            branch2_out_list.append(branch2_out)

        # 拼接所有 batch 的输出
        branch1_out = torch.stack(branch1_out_list, dim=0)  # 形状为 (B, num_windows, window_size, 1)
        branch2_out = torch.stack(branch2_out_list, dim=0)  # 形状为 (B, num_windows, 1, embed_dims)

        return branch1_out, branch2_out


class MultiBranchFeatureExtractor2(nn.Module):
    def __init__(self, embed_dims):
        super(MultiBranchFeatureExtractor2, self).__init__()

        # 分支1：多尺度感受野特征提取
        self.conv1 = nn.Conv1d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1)  # 3x3 卷积
        self.conv2 = nn.Conv1d(embed_dims, embed_dims, kernel_size=5, stride=1, padding=2)  # 5x5 卷积
        self.conv3 = nn.Conv1d(embed_dims, embed_dims, kernel_size=7, stride=1, padding=3)  # 7x7 卷积

        # 降维卷积：将 embed_dims 从原始的 96 降到 1
        # self.down_conv = nn.Sequential(
        #     nn.Conv1d(embed_dims // 2, embed_dims // 4, kernel_size=1, stride=1, padding=0),
        #     nn.Conv1d(embed_dims // 4, 12, kernel_size=1, stride=1, padding=0),
        #     nn.Conv1d(12, 1, kernel_size=1, stride=1, padding=0)
        # )
        # 分支2：基于window_size维度的自适应最大池化
        self.adaptive_pool1 = nn.AdaptiveMaxPool1d(1)  # 将window_size维度池化为1
        self.adaptive_pool2 = nn.AdaptiveMaxPool1d(1)

    def forward(self, x):
        """
        Args:
            x (tensor): 输入特征图，形状为 (num_windows, window_size, embed_dims)

        Returns:
            branch1_out (tensor): 分支1输出，形状为 (num_windows, 1, 1)
            branch2_out (tensor): 分支2输出，形状为 (num_windows, 1, embed_dims)
        """

        # 分支1 - 多尺度感受野特征提取
        x1 = x.permute(0, 2, 1)  # 变换维度为 (num_windows, embed_dims, window_size) 以适配 Conv1d
        conv_out1 = self.conv1(x1)  # 使用 3x3 卷积
        conv_out2 = self.conv2(x1)  # 使用 5x5 卷积
        conv_out3 = self.conv3(x1)  # 使用 7x7 卷积

        # 将多尺度卷积输出合并
        # branch1_out = torch.cat([conv_out1, conv_out2, conv_out3],
        #                         dim=1)  # 结果形状为 (num_windows, embed_dims * 3, window_size)
        branch1_out = conv_out1 + conv_out2 + conv_out3  # 结果形状为 (num_windows, embed_dims * 3, window_size)

        # 对多尺度特征应用降维卷积，将embed_dims降到1
        # branch1_out = self.down_conv(branch1_out)  # 变换为 (num_windows, 1, window_size)
        branch1_out = branch1_out.permute(0, 2, 1)

        # 分支2 - 基于window_size维度的自适应最大池化
        x2 = x.permute(0, 2, 1)  # 变换维度为 (num_windows, embed_dims, window_size) 以适配 AdaptiveMaxPool1d
        branch2_out = x2 * self.adaptive_pool2(self.adaptive_pool1(x2).permute(2, 1, 0))  # 池化操作，输出形状为 (num_windows, embed_dims, 1)-->(1*96*1)
        # branch2_out = branch2_out.permute(0, 2, 1)  # 变换维度为 (num_windows, 1, embed_dims)
        branch2_out = branch2_out.permute(0, 2, 1)

        return branch1_out, branch2_out


class MultiBranchFeatureExtractor(nn.Module):
    def __init__(self, embed_dims):
        super(MultiBranchFeatureExtractor, self).__init__()

        # 分支1：多尺度感受野特征提取
        self.conv1 = nn.Conv1d(embed_dims, embed_dims // 2, kernel_size=3, stride=1, padding=1)  # 3x3 卷积
        self.conv2 = nn.Conv1d(embed_dims, embed_dims // 2, kernel_size=5, stride=1, padding=2)  # 5x5 卷积
        self.conv3 = nn.Conv1d(embed_dims, embed_dims // 2, kernel_size=7, stride=1, padding=3)  # 7x7 卷积

        # 降维卷积：将 embed_dims 从原始的 96 降到 1
        self.down_conv = nn.Sequential(
            nn.Conv1d(embed_dims // 2, embed_dims // 4, kernel_size=1, stride=1, padding=0),
            nn.Conv1d(embed_dims // 4, 12, kernel_size=1, stride=1, padding=0),
            nn.Conv1d(12, 1, kernel_size=1, stride=1, padding=0)
        )
        # 分支2：基于window_size维度的自适应最大池化
        self.adaptive_pool1 = nn.AdaptiveMaxPool1d(1)  # 将window_size维度池化为1
        self.adaptive_pool2 = nn.AdaptiveMaxPool1d(1)

    def forward(self, x):
        """
        Args:
            x (tensor): 输入特征图，形状为 (B*num_windows, window_size, embed_dims)

        Returns:
            branch1_out (tensor): 分支1输出，形状为 (B*num_windows, 1, 1)
            branch2_out (tensor): 分支2输出，形状为 (B*num_windows, 1, embed_dims)
        """

        # 分支1 - 多尺度感受野特征提取
        x1 = x.permute(0, 2, 1)  # 变换维度为 (num_windows, embed_dims, window_size) 以适配 Conv1d
        conv_out1 = self.conv1(x1)  # 使用 3x3 卷积
        conv_out2 = self.conv2(x1)  # 使用 5x5 卷积
        conv_out3 = self.conv3(x1)  # 使用 7x7 卷积

        # 将多尺度卷积输出合并
        # branch1_out = torch.cat([conv_out1, conv_out2, conv_out3],
        #                         dim=1)  # 结果形状为 (num_windows, embed_dims * 3, window_size)
        branch1_out = conv_out1 + conv_out2 + conv_out3  # 结果形状为 (num_windows, embed_dims * 3, window_size)

        # 对多尺度特征应用降维卷积，将embed_dims降到1
        branch1_out = self.down_conv(branch1_out)  # 变换为 (num_windows, 1, window_size)
        branch1_out = branch1_out.permute(0, 2, 1)

        # 分支2 - 基于window_size维度的自适应最大池化
        x2 = x.permute(0, 2, 1)  # 变换维度为 (num_windows, embed_dims, window_size) 以适配 AdaptiveMaxPool1d
        branch2_out = x2 * self.adaptive_pool2(self.adaptive_pool1(x2).permute(2, 1, 0))  # 池化操作，输出形状为 (num_windows, embed_dims, 1)-->(1*96*1)
        # branch2_out = branch2_out.permute(0, 2, 1)  # 变换维度为 (num_windows, 1, embed_dims)
        branch2_out = branch2_out.permute(0, 2, 1)

        return branch1_out, branch2_out


# class ConsistencyLossTarget:
#     def __init__(self, initial_loss):
#         """
#         初始化目标损失类。
#         :param initial_loss: consistency_loss 的初始值，用于动态计算目标值
#         """
#         self.initial_loss = initial_loss
#
#     def compute_loss(self, current_loss):
#         """
#         计算目标损失。
#         :param current_loss: 当前的 consistency_loss
#         :return: target_loss
#         """
#         # 目标值为初始损失的 0.8 倍
#         target_value = 0.8 * self.initial_loss
#         # 计算目标损失
#         target_loss = F.relu(current_loss - target_value)
#         return target_loss
# class TargetLossWithEDecay(nn.Module):
#     def __init__(self, initial_loss, total_epochs=12, target_factor=0.97):
#         super(TargetLossWithEDecay, self).__init__()
#         self.initial_loss = initial_loss
#         self.total_epochs = total_epochs
#         self.target_factor = target_factor  # 目标损失的系数
#
#     def forward(self, current_epoch):
#         """
#         计算目标损失与当前损失之间的差异，并返回损失。
#
#         Args:
#             current_loss (tensor): 当前计算的损失值。
#             current_epoch (int): 当前的epoch，决定目标损失的衰减。
#
#         Returns:
#             loss (tensor): 最终的损失值，包含了目标损失的差异。
#         """
#         # 获取当前epoch的目标损失
#         target_loss = torch.exp(current_epoch * torch.log(torch.tensor(self.target_factor)) / torch.tensor(self.total_epochs)) * self.initial_loss
#         loss_l1 = F.mse_loss(self.initial_loss, target_loss) * 1e6
#         # loss_diff = torch.exp(self.initial_loss * decay_factor) + 1e-5
#
#         return loss_l1  # 求平均值
#
#
# class TargetLossWithMeanDecay(nn.Module):
#     def __init__(self, initial_loss, total_epochs=12, target_factor=0.97):
#         super(TargetLossWithMeanDecay, self).__init__()
#         self.initial_loss = initial_loss
#         self.total_epochs = total_epochs
#         self.target_factor = target_factor  # 目标损失的系数
#
#     def forward(self, current_epoch):
#         """
#         计算目标损失与当前损失之间的差异，并返回损失。
#
#         Args:
#             current_loss (tensor): 当前计算的损失值。
#             current_epoch (int): 当前的epoch，决定目标损失的衰减。
#
#         Returns:
#             loss (tensor): 最终的损失值，包含了目标损失的差异。
#         """
#         # 获取当前epoch的目标损失
#         target_loss = torch.exp(torch.log(torch.tensor(self.target_factor)) / torch.tensor(self.total_epochs)) * self.initial_loss
#         loss_l1 = F.mse_loss(self.initial_loss, target_loss) * 1e6
#         # loss_diff = torch.exp(self.initial_loss * decay_factor) + 1e-5
#
#         return loss_l1  # 求平均值
#
#
# class TargetLossWithDecay(nn.Module):
#     def __init__(self, initial_loss, total_epochs=12, target_factor=0.9):
#         super(TargetLossWithDecay, self).__init__()
#         self.initial_loss = initial_loss
#         self.total_epochs = total_epochs
#         self.target_factor = target_factor  # 目标损失的系数
#
#     def forward(self, current_epoch):
#         """
#         计算目标损失与当前损失之间的差异，并返回损失。
#
#         Args:
#             current_loss (tensor): 当前计算的损失值。
#             current_epoch (int): 当前的epoch，决定目标损失的衰减。
#
#         Returns:
#             loss (tensor): 最终的损失值，包含了目标损失的差异。
#         """
#         # 获取当前epoch的目标损失
#         decay_factor = 1 - (current_epoch / self.total_epochs) * self.target_factor
#         loss_diff = torch.exp(self.initial_loss * decay_factor) + 1e-5
#
#         return loss_diff  # 求平均值


# # only compute similarity as extra loss
# class WindowMSA_PatchDehaze(BaseModule):
#     """Window based multi-head self-attention (W-MSA) module with relative
#     position bias.
#
#     Args:
#         embed_dims (int): Number of input channels.
#         num_heads (int): Number of attention heads.
#         window_size (tuple[int]): The height and width of the window.
#         qkv_bias (bool, optional):  If True, add a learnable bias to q, k, v.
#             Default: True.
#         qk_scale (float | None, optional): Override default qk scale of
#             head_dim ** -0.5 if set. Default: None.
#         attn_drop_rate (float, optional): Dropout ratio of attention weight.
#             Default: 0.0
#         proj_drop_rate (float, optional): Dropout ratio of output. Default: 0.
#         init_cfg (dict | None, optional): The Config for initialization.
#             Default: None.
#     """
#
#     def __init__(self,
#                  embed_dims,
#                  num_heads,
#                  window_size,
#                  qkv_bias=True,
#                  qk_scale=None,
#                  attn_drop_rate=0.,
#                  proj_drop_rate=0.,
#                  init_cfg=None):
#
#         super().__init__()
#         self.embed_dims = embed_dims
#         self.window_size = window_size  # Wh, Ww
#         self.num_heads = num_heads
#         head_embed_dims = embed_dims // num_heads
#         self.scale = qk_scale or head_embed_dims**-0.5
#         self.init_cfg = init_cfg
#
#         # define a parameter table of relative position bias
#         self.relative_position_bias_table = nn.Parameter(
#             torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1),
#                         num_heads))  # 2*Wh-1 * 2*Ww-1, nH
#
#         # About 2x faster than original impl
#         Wh, Ww = self.window_size
#         rel_index_coords = self.double_step_seq(2 * Ww - 1, Wh, 1, Ww)
#         rel_position_index = rel_index_coords + rel_index_coords.T
#         rel_position_index = rel_position_index.flip(1).contiguous()
#         self.register_buffer('relative_position_index', rel_position_index)
#
#         self.patch_dehaze = nn.Sequential(
#             nn.Linear(embed_dims, embed_dims // 4),
#             nn.Linear(embed_dims // 4, 4))
#         self.patch_dehaze_reduce_channel = nn.Conv2d(embed_dims, embed_dims // 4, kernel_size=1)
#
#         self.qkv = nn.Linear(embed_dims, embed_dims * 3, bias=qkv_bias)
#         self.attn_drop = nn.Dropout(attn_drop_rate)
#         self.proj = nn.Linear(embed_dims, embed_dims)
#         self.proj_drop = nn.Dropout(proj_drop_rate)
#
#         self.softmax = nn.Softmax(dim=-1)
#
#     def init_weights(self):
#         trunc_normal_(self.relative_position_bias_table, std=0.02)
#
#     def forward(self, x, H_pad, W_pad, mask=None):
#         """
#         Args:
#
#             x (tensor): input features with shape of (num_windows*B, N, C)
#             mask (tensor | None, Optional): mask with shape of (num_windows,
#                 Wh*Ww, Wh*Ww), value should be between (-inf, 0].
#         """
#         B, N, C = x.shape
#
#         # patch_dehaze
#         x_dehaze = self.patch_dehaze(x)
#         K_deh, B_deh = torch.split(x_dehaze, (1, 3), dim=2)
#         B_deh = B_deh.repeat(1, 1, C // 3)
#         x = K_deh * x + B_deh + x
#         # calculate cosine similarity after shifting dehazed feature by 1 pixel
#         x_resize = x.view(-1, H_pad, W_pad, C).permute(0, 3, 1, 2)
#         # x_resize = self.patch_dehaze_reduce_channel(x_resize)
#         # # 向右平移特征图
#         # shifted_features_right = torch.roll(x_resize, shifts=1, dims=3)
#         # # 向下平移特征图
#         # shifted_features_down = torch.roll(x_resize, shifts=1, dims=2)
#
#         shifted_features = torch.roll(x_resize, shifts=(1, 1), dims=(3, 2))
#
#         # # 计算原特征图和向右平移特征图的余弦相似度
#         # similarity_right = F.cosine_similarity(x_resize, shifted_features_right, dim=1)
#         # # 计算原特征图和向下平移特征图的余弦相似度
#         # similarity_down = F.cosine_similarity(x_resize, shifted_features_down, dim=1)
#
#         # similarity_total = (similarity_down.mean() + similarity_right.mean()) / 2
#         similarity_total = F.cosine_similarity(x_resize[:, :, 1:, 1:], shifted_features[:, :, :H_pad-1, :W_pad-1], dim=1).mean()
#
#         # 计算一致性损失
#         # consistency_loss = (1 - similarity_right).mean() + (1 - similarity_down).mean()
#         consistency_loss = similarity_total
#
#         # with open("similarity_total.txt", "a") as sim_file:
#         #     sim_file.write(f"{similarity_total.item()}\n")
#         #
#         # with open("consistency_loss.txt", "a") as loss_file:
#         #     loss_file.write(f"{consistency_loss.item()}\n")
#
#
#         qkv = self.qkv(x).reshape(B, N, 3, self.num_heads,
#                                   C // self.num_heads).permute(2, 0, 3, 1, 4)
#
#         # qkv = self.qkv(x).reshape(B, N, 3, self.num_heads,
#         #                           C // self.num_heads).permute(2, 0, 3, 1, 4)
#         # make torchscript happy (cannot use tensor as tuple)
#         q, k, v = qkv[0], qkv[1], qkv[2]
#
#         q = q * self.scale
#         attn = (q @ k.transpose(-2, -1))
#
#         relative_position_bias = self.relative_position_bias_table[
#             self.relative_position_index.view(-1)].view(
#                 self.window_size[0] * self.window_size[1],
#                 self.window_size[0] * self.window_size[1],
#                 -1)  # Wh*Ww,Wh*Ww,nH
#         relative_position_bias = relative_position_bias.permute(
#             2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
#         attn = attn + relative_position_bias.unsqueeze(0)
#
#         if mask is not None:
#             nW = mask.shape[0]
#             attn = attn.view(B // nW, nW, self.num_heads, N,
#                              N) + mask.unsqueeze(1).unsqueeze(0)
#             attn = attn.view(-1, self.num_heads, N, N)
#         attn = self.softmax(attn)
#
#         attn = self.attn_drop(attn)
#
#         x = (attn @ v).transpose(1, 2).reshape(B, N, C)
#         x = self.proj(x)
#         x = self.proj_drop(x)
#         return x, consistency_loss
#
#     @staticmethod
#     def double_step_seq(step1, len1, step2, len2):
#         seq1 = torch.arange(0, step1 * len1, step1)
#         seq2 = torch.arange(0, step2 * len2, step2)
#         return (seq1[:, None] + seq2[None, :]).reshape(1, -1)


class AmplifyDifferenceLoss(nn.Module):
    def __init__(self, mode='l1', epsilon=1e-6, weight=1.0):
        """
        初始化参数：
        - mode: 损失计算方式，'mse' 或 'l1'。
        - weight: 损失项的权重。
        """
        super(AmplifyDifferenceLoss, self).__init__()
        self.mode = mode
        self.epsilon = epsilon
        self.weight = weight

    def forward(self, dehazed_feature, hazy_feature):
        """
        Args:
            dehazed_feature (tensor): 去雾特征。
            hazy_feature (tensor): 有雾特征。

        Returns:
            loss (tensor): 放大特征差异的损失。
        """
        if self.mode == 'mse':
            # 负的 MSE 损失
            loss = 1 / (F.mse_loss(dehazed_feature, hazy_feature.detach()) + self.epsilon)
            # diff = F.mse_loss(dehazed_feature, hazy_feature.detach())
            # loss = - torch.log(diff + self.epsilon)
        elif self.mode == 'l1':
            # 负的 L1 损失
            loss = 1 / (F.l1_loss(dehazed_feature, hazy_feature.detach()) + self.epsilon)
            # diff = F.l1_loss(dehazed_feature, hazy_feature.detach())
            # loss = - torch.log(diff + self.epsilon)
        else:
            raise ValueError("Unsupported mode. Choose 'mse' or 'l1'.")

        return self.weight * loss


class SimilarityLoss(nn.Module):
    def __init__(self, similarity_current, total_epochs=12, target_factor=0.97):
        """
        初始化参数:
        - similarity_current: 当前计算出的相似度（小于1的数）
        - current_epoch: 当前训练轮次
        - total_epochs: 总训练轮次
        - target_factor: similarity_target 相对 similarity_current 的倍数（小于1）
        """
        super(SimilarityLoss, self).__init__()
        self.similarity_current = similarity_current
        self.total_epochs = total_epochs
        self.target_factor = target_factor

    def forward(self, current_epoch):
        """
        前向计算 loss
        """

        # 指数衰减方式计算目标 similarity 的分布
        decay_rate = torch.exp(torch.log(torch.tensor(self.target_factor)) / torch.tensor(self.total_epochs))
        target_similarity_epoch = self.similarity_current * (decay_rate ** np.log(current_epoch))
        # target_similarity_epoch = self.similarity_current * (decay_rate ** current_epoch)

        # target_similarity_epoch = target_similarity_epoch.detach()  # 确保目标值不参与梯度计算

        # L2 损失计算 similarity 向目标值靠拢
        # loss = F.l1_loss(self.similarity_current, target_similarity_epoch) * 3 / (current_epoch + 1)
        loss = 10 * F.l1_loss(self.similarity_current, target_similarity_epoch) * 3 / current_epoch

        # 添加正则项，避免过小梯度
        # reg_loss = 1 / (self.similarity_current + self.epsilon)
        # total_loss = loss + 0.01 * reg_loss  # 适当平衡正则项权重

        # return total_loss

        return loss


class SimilarityLoss2(nn.Module):
    def __init__(self, similarity_current, total_epochs=12, target_factor=0.8, epsilon=1e-6):
        super(SimilarityLoss2, self).__init__()
        self.similarity_current = similarity_current
        self.total_epochs = total_epochs
        self.target_factor = target_factor
        self.epsilon = epsilon

    def forward(self, current_epoch):
        # 动态调整目标值（线性衰减或指数衰减）
        decay_rate = torch.exp(torch.log(torch.tensor(self.target_factor)) / torch.tensor(self.total_epochs))
        target_similarity_epoch = self.similarity_current * (decay_rate ** np.log(current_epoch + 1))

        # 计算 L1 损失（放大权重因子）
        loss = 10.0 * F.l1_loss(self.similarity_current, target_similarity_epoch.detach()) * 3 / current_epoch

        # 添加正则项避免梯度过小
        # reg_loss = 1 / (torch.abs(self.similarity_current - target_similarity_epoch.detach()))
        # total_loss = loss + 0.01 * reg_loss

        return loss



class WindowMSA_PatchDehaze(BaseModule):
    """Window based multi-head self-attention (W-MSA) module with relative
    position bias.

    Args:
        embed_dims (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (tuple[int]): The height and width of the window.
        qkv_bias (bool, optional):  If True, add a learnable bias to q, k, v.
            Default: True.
        qk_scale (float | None, optional): Override default qk scale of
            head_dim ** -0.5 if set. Default: None.
        attn_drop_rate (float, optional): Dropout ratio of attention weight.
            Default: 0.0
        proj_drop_rate (float, optional): Dropout ratio of output. Default: 0.
        init_cfg (dict | None, optional): The Config for initialization.
            Default: None.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 window_size,
                 qkv_bias=True,
                 qk_scale=None,
                 attn_drop_rate=0.,
                 proj_drop_rate=0.,
                 init_cfg=None):

        super().__init__()
        self.embed_dims = embed_dims
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_embed_dims = embed_dims // num_heads
        self.scale = qk_scale or head_embed_dims**-0.5
        self.init_cfg = init_cfg

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1),
                        num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # About 2x faster than original impl
        Wh, Ww = self.window_size
        rel_index_coords = self.double_step_seq(2 * Ww - 1, Wh, 1, Ww)
        rel_position_index = rel_index_coords + rel_index_coords.T
        rel_position_index = rel_position_index.flip(1).contiguous()
        self.register_buffer('relative_position_index', rel_position_index)

        # self.patch_dehaze = nn.Sequential(
        #     nn.Linear(embed_dims, embed_dims // 4),
        #     nn.Linear(embed_dims // 4, 4))
        # self.patch_dehaze_reduce_channel = nn.Conv2d(embed_dims, embed_dims // 4, kernel_size=1)
        self.patch_dehaze = MultiBranchFeatureExtractor3(embed_dims=embed_dims)

        self.qkv = nn.Linear(embed_dims, embed_dims * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop_rate)
        self.proj = nn.Linear(embed_dims, embed_dims)
        self.proj_drop = nn.Dropout(proj_drop_rate)

        self.softmax = nn.Softmax(dim=-1)

    def init_weights(self):
        trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x, H_pad, W_pad, epoch, decay_factor, mask=None):
        """
        Args:

            x (tensor): input features with shape of (num_windows*B, N, C)
            mask (tensor | None, Optional): mask with shape of (num_windows,
                Wh*Ww, Wh*Ww), value should be between (-inf, 0].
        """
        Batch_size, Num_windows, N, C = x.shape
        B = Batch_size * Num_windows
        # epsilon = 1e-6

        # patch_dehaze
        # x_dehaze = self.patch_dehaze(x)
        # K_deh, B_deh = torch.split(x_dehaze, (1, 3), dim=2)
        # B_deh = B_deh.repeat(1, 1, C // 3)

        cur_epoch = epoch

        # DehazeFormer manner
        # K_deh, A_deh = self.patch_dehaze(x)
        # x = K_deh * x + A_deh * K_deh + x

        # A & t seperately
        t_deh, A_deh = self.patch_dehaze(x)
        t_deh = t_deh.expand_as(x)
        A_deh = A_deh.expand_as(x)
        x_dehazed = ((x - A_deh) / t_deh + A_deh).view(-1, N, C)
        # # calculate cosine similarity after shifting dehazed feature by 1 pixel
        # if cur_epoch > 1:
        #     x_resize = x.view(-1, H_pad, W_pad, C).permute(0, 3, 1, 2)
        #     # x_resize = self.patch_dehaze_reduce_channel(x_resize)
        #     # # 向右平移特征图
        #     # shifted_features_right = torch.roll(x_resize, shifts=1, dims=3)
        #     # # 向下平移特征图
        #     # shifted_features_down = torch.roll(x_resize, shifts=1, dims=2)
        #
        #     shifted_features = torch.roll(x_resize, shifts=(1, 1), dims=(3, 2))
        #
        #     # # 计算原特征图和向右平移特征图的余弦相似度
        #     # similarity_right = F.cosine_similarity(x_resize, shifted_features_right, dim=1)
        #     # # 计算原特征图和向下平移特征图的余弦相似度
        #     # similarity_down = F.cosine_similarity(x_resize, shifted_features_down, dim=1)
        #
        #     # similarity_total = (similarity_down.mean() + similarity_right.mean()) / 2
        #     similarity_total = F.cosine_similarity(x_resize[:, :, 1:, 1:], shifted_features[:, :, 1:, 1:], dim=1).mean()
        #     # assert similarity_total > 0
        #
        #     # 计算一致性损失
        #     # loss_calculator = TargetLossWithDecay(initial_loss=similarity_total)
        #     # loss_calculator = TargetLossWithMeanDecay(initial_loss=similarity_total, target_factor=0.97)
        #     # loss_calculator = TargetLossWithEDecay(initial_loss=similarity_total)
        #     loss_calculator = SimilarityLoss(similarity_current=similarity_total, target_factor=decay_factor)
        #     consistency_loss = loss_calculator(cur_epoch)
        #
        #     # 幅值损失
        #     magnitude_diff = torch.abs(x_resize.norm(dim=1) - shifted_features.norm(dim=1)).mean()
        #     consistency_loss += 0.1 * magnitude_diff

        # calculate cosine similarity after shifting dehazed feature by 1 pixel
        DifLoss_calculator = AmplifyDifferenceLoss(mode='l1', weight=1e-2)
        DifLoss = DifLoss_calculator(x_dehazed, x.view(-1, N, C))

        # consistency_loss = 0
        if cur_epoch > 1:
            x_resize = x_dehazed.view(-1, H_pad, W_pad, C).permute(0, 3, 1, 2)
            # x_resize = self.patch_dehaze_reduce_channel(x_resize)
            # # 向右平移特征图
            # shifted_features_right = torch.roll(x_resize, shifts=1, dims=3)
            # # 向下平移特征图
            # shifted_features_down = torch.roll(x_resize, shifts=1, dims=2)

            shifted_features = torch.roll(x_resize, shifts=(1, 1), dims=(3, 2))

            # # 计算原特征图和向右平移特征图的余弦相似度
            # similarity_right = F.cosine_similarity(x_resize, shifted_features_right, dim=1)
            # # 计算原特征图和向下平移特征图的余弦相似度
            # similarity_down = F.cosine_similarity(x_resize, shifted_features_down, dim=1)

            # similarity_total = (similarity_down.mean() + similarity_right.mean()) / 2

            consistency_total = []
            for b in range(x_resize.size(0)):  # 针对每张图像单独计算
                original = x_resize[b, :, 1:, 1:]  # 原特征 (C, H-1, W-1)
                shifted = shifted_features[b, :, 1:, 1:]  # 平移后特征 (C, H-1, W-1)

                # 将特征展平为 (C, H*W)
                original_flat = original.contiguous().view(original.size(0), -1)
                shifted_flat = shifted.contiguous().view(shifted.size(0), -1)

                # 计算余弦相似度并取均值
                similarity = (F.cosine_similarity(original_flat, shifted_flat, dim=1).mean() +
                              F.cosine_similarity(original_flat, shifted_flat, dim=0).mean()) / 2

                # with open("dehaze_similarities_0.14_decay976.txt", "a") as sim_file:
                #     sim_file.write(f"{similarity.item()}\n")

                loss_calculator = SimilarityLoss(similarity_current=similarity, target_factor=decay_factor)
                consistency_per_img = loss_calculator(cur_epoch)

                # 幅值损失
                # magnitude_diff = torch.abs(original_flat.norm(dim=1) - shifted_flat.norm(dim=1)).mean()
                # consistency_per_img += 0.1 * magnitude_diff

                consistency_total.append(consistency_per_img)


            # consistency_loss = torch.stack(consistency_total).mean() + DifLoss
            consistency_loss = torch.stack(consistency_total).mean() / (DifLoss + 1e-7)
            # assert similarity_total > 0

            # 计算一致性损失
            # loss_calculator = TargetLossWithDecay(initial_loss=similarity_total)
            # loss_calculator = TargetLossWithMeanDecay(initial_loss=similarity_total, target_factor=0.97)
            # loss_calculator = TargetLossWithEDecay(initial_loss=similarity_total)


        else:
            # consistency_loss += DifLoss
            consistency_loss = None

        # with open("similarity_total.txt", "a") as sim_file:
        #     sim_file.write(f"{similarity_total.item()}\n")
        #
        # with open("consistency_loss.txt", "a") as loss_file:
        #     loss_file.write(f"{consistency_loss.item()}\n")

        qkv = self.qkv(x_dehazed).reshape(B, N, 3, self.num_heads,
                                  C // self.num_heads).permute(2, 0, 3, 1, 4)
        # make torchscript happy (cannot use tensor as tuple)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)].view(
                self.window_size[0] * self.window_size[1],
                self.window_size[0] * self.window_size[1],
                -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(
            2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B // nW, nW, self.num_heads, N,
                             N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x_dehazed = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x_dehazed = self.proj(x_dehazed)
        x_dehazed = self.proj_drop(x_dehazed)
        # consistency_loss = None
        return x_dehazed, consistency_loss

    @staticmethod
    def double_step_seq(step1, len1, step2, len2):
        seq1 = torch.arange(0, step1 * len1, step1)
        seq2 = torch.arange(0, step2 * len2, step2)
        return (seq1[:, None] + seq2[None, :]).reshape(1, -1)


class WindowMSA(BaseModule):
    """Window based multi-head self-attention (W-MSA) module with relative
    position bias.

    Args:
        embed_dims (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (tuple[int]): The height and width of the window.
        qkv_bias (bool, optional):  If True, add a learnable bias to q, k, v.
            Default: True.
        qk_scale (float | None, optional): Override default qk scale of
            head_dim ** -0.5 if set. Default: None.
        attn_drop_rate (float, optional): Dropout ratio of attention weight.
            Default: 0.0
        proj_drop_rate (float, optional): Dropout ratio of output. Default: 0.
        init_cfg (dict | None, optional): The Config for initialization.
            Default: None.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 window_size,
                 qkv_bias=True,
                 qk_scale=None,
                 attn_drop_rate=0.,
                 proj_drop_rate=0.,
                 init_cfg=None):

        super().__init__()
        self.embed_dims = embed_dims
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_embed_dims = embed_dims // num_heads
        self.scale = qk_scale or head_embed_dims**-0.5
        self.init_cfg = init_cfg

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1),
                        num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # About 2x faster than original impl
        Wh, Ww = self.window_size
        rel_index_coords = self.double_step_seq(2 * Ww - 1, Wh, 1, Ww)
        rel_position_index = rel_index_coords + rel_index_coords.T
        rel_position_index = rel_position_index.flip(1).contiguous()
        self.register_buffer('relative_position_index', rel_position_index)

        self.qkv = nn.Linear(embed_dims, embed_dims * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop_rate)
        self.proj = nn.Linear(embed_dims, embed_dims)
        self.proj_drop = nn.Dropout(proj_drop_rate)

        self.softmax = nn.Softmax(dim=-1)

    def init_weights(self):
        trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x, mask=None):
        """
        Args:

            x (tensor): input features with shape of (num_windows*B, N, C)
            mask (tensor | None, Optional): mask with shape of (num_windows,
                Wh*Ww, Wh*Ww), value should be between (-inf, 0].
        """
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads,
                                  C // self.num_heads).permute(2, 0, 3, 1, 4)
        # make torchscript happy (cannot use tensor as tuple)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)].view(
                self.window_size[0] * self.window_size[1],
                self.window_size[0] * self.window_size[1],
                -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(
            2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B // nW, nW, self.num_heads, N,
                             N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    @staticmethod
    def double_step_seq(step1, len1, step2, len2):
        seq1 = torch.arange(0, step1 * len1, step1)
        seq2 = torch.arange(0, step2 * len2, step2)
        return (seq1[:, None] + seq2[None, :]).reshape(1, -1)


class ShiftWindowMSA(BaseModule):
    """Shifted Window Multihead Self-Attention Module.

    Args:
        embed_dims (int): Number of input channels.
        num_heads (int): Number of attention heads.
        window_size (int): The height and width of the window.
        shift_size (int, optional): The shift step of each window towards
            right-bottom. If zero, act as regular window-msa. Defaults to 0.
        qkv_bias (bool, optional): If True, add a learnable bias to q, k, v.
            Default: True
        qk_scale (float | None, optional): Override default qk scale of
            head_dim ** -0.5 if set. Defaults: None.
        attn_drop_rate (float, optional): Dropout ratio of attention weight.
            Defaults: 0.
        proj_drop_rate (float, optional): Dropout ratio of output.
            Defaults: 0.
        dropout_layer (dict, optional): The dropout_layer used before output.
            Defaults: dict(type='DropPath', drop_prob=0.).
        init_cfg (dict, optional): The extra config for initialization.
            Default: None.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 window_size,
                 shift_size=0,
                 qkv_bias=True,
                 qk_scale=None,
                 attn_drop_rate=0,
                 proj_drop_rate=0,
                 dropout_layer=dict(type='DropPath', drop_prob=0.),
                 init_cfg=None):
        super().__init__(init_cfg)

        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        assert 0 <= self.shift_size < self.window_size

        if num_heads == 3 and self.shift_size == 0:
            self.w_msa = WindowMSA_PatchDehaze(
                embed_dims=embed_dims,
                num_heads=num_heads,
                window_size=to_2tuple(window_size),
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop_rate=attn_drop_rate,
                proj_drop_rate=proj_drop_rate,
                init_cfg=None)
        else:
            self.w_msa = WindowMSA(
                embed_dims=embed_dims,
                num_heads=num_heads,
                window_size=to_2tuple(window_size),
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop_rate=attn_drop_rate,
                proj_drop_rate=proj_drop_rate,
                init_cfg=None)

        self.drop = build_dropout(dropout_layer)

    def forward(self, query, hw_shape, epoch, decay_factor):
        B, L, C = query.shape
        H, W = hw_shape
        assert L == H * W, 'input feature has wrong size'
        query = query.view(B, H, W, C)

        # pad feature maps to multiples of window size
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        query = F.pad(query, (0, 0, 0, pad_r, 0, pad_b))
        H_pad, W_pad = query.shape[1], query.shape[2]

        # cyclic shift
        if self.shift_size > 0:
            shifted_query = torch.roll(
                query,
                shifts=(-self.shift_size, -self.shift_size),
                dims=(1, 2))

            # calculate attention mask for SW-MSA
            img_mask = torch.zeros((1, H_pad, W_pad, 1), device=query.device)
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size,
                              -self.shift_size), slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size,
                              -self.shift_size), slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1

            # nW, window_size, window_size, 1
            mask_windows = self.window_partition(img_mask)
            mask_windows = mask_windows.view(
                -1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0,
                                              float(-100.0)).masked_fill(
                                                  attn_mask == 0, float(0.0))
        else:
            shifted_query = query
            attn_mask = None

        # original definition
        # # nW*B, window_size, window_size, C
        # query_windows = self.window_partition(shifted_query)
        # # nW*B, window_size*window_size, C
        # query_windows = query_windows.view(-1, self.window_size**2, C)

        # W-MSA/SW-MSA (nW*B, window_size*window_size, C)
        if self.num_heads == 3 and self.shift_size == 0:
            # B, nW, window_size, window_size, C
            query_windows = self.bs_window_partition(shifted_query)
            # B, nW, window_size*window_size, C
            query_windows = query_windows.view(B, -1, self.window_size ** 2, C)
            attn_windows, consistency_loss = self.w_msa(query_windows, H_pad, W_pad, epoch, decay_factor, mask=attn_mask)
            # merge windows
            attn_windows = attn_windows.view(-1, self.window_size,
                                             self.window_size, C)

            # B H' W' C
            shifted_x = self.window_reverse(attn_windows, H_pad, W_pad)
            # reverse cyclic shift
            if self.shift_size > 0:
                x = torch.roll(
                    shifted_x,
                    shifts=(self.shift_size, self.shift_size),
                    dims=(1, 2))
            else:
                x = shifted_x

            if pad_r > 0 or pad_b:
                x = x[:, :H, :W, :].contiguous()

            x = x.view(B, H * W, C)

            x = self.drop(x)
            return x, consistency_loss
        else:
            # nW*B, window_size, window_size, C
            query_windows = self.window_partition(shifted_query)
            # nW*B, window_size*window_size, C
            query_windows = query_windows.view(-1, self.window_size ** 2, C)
            attn_windows = self.w_msa(query_windows, mask=attn_mask)

            # merge windows
            attn_windows = attn_windows.view(-1, self.window_size,
                                             self.window_size, C)

            # B H' W' C
            shifted_x = self.window_reverse(attn_windows, H_pad, W_pad)
            # reverse cyclic shift
            if self.shift_size > 0:
                x = torch.roll(
                    shifted_x,
                    shifts=(self.shift_size, self.shift_size),
                    dims=(1, 2))
            else:
                x = shifted_x

            if pad_r > 0 or pad_b:
                x = x[:, :H, :W, :].contiguous()

            x = x.view(B, H * W, C)

            x = self.drop(x)
            consistency_loss = None

            return x, consistency_loss

    def window_reverse(self, windows, H, W):
        """
        Args:
            windows: (num_windows*B, window_size, window_size, C)
            H (int): Height of image
            W (int): Width of image
        Returns:
            x: (B, H, W, C)
        """
        window_size = self.window_size
        B = int(windows.shape[0] / (H * W / window_size / window_size))
        x = windows.view(B, H // window_size, W // window_size, window_size,
                         window_size, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
        return x

    def window_partition(self, x):
        """
        Args:
            x: (B, H, W, C)
        Returns:
            windows: (num_windows*B, window_size, window_size, C)
        """
        B, H, W, C = x.shape
        window_size = self.window_size
        x = x.view(B, H // window_size, window_size, W // window_size,
                   window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        windows = windows.view(-1, window_size, window_size, C)
        return windows

    def bs_window_partition(self, x):
        """
        Args:
            x: (B, H, W, C)
        Returns:
            windows: (num_windows*B, window_size, window_size, C)
        """
        B, H, W, C = x.shape
        window_size = self.window_size
        x = x.view(B, H // window_size, window_size, W // window_size,
                   window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        windows = windows.view(B, -1, window_size, window_size, C)
        return windows


class SwinBlock(BaseModule):
    """"
    Args:
        embed_dims (int): The feature dimension.
        num_heads (int): Parallel attention heads.
        feedforward_channels (int): The hidden dimension for FFNs.
        window_size (int, optional): The local window scale. Default: 7.
        shift (bool, optional): whether to shift window or not. Default False.
        qkv_bias (bool, optional): enable bias for qkv if True. Default: True.
        qk_scale (float | None, optional): Override default qk scale of
            head_dim ** -0.5 if set. Default: None.
        drop_rate (float, optional): Dropout rate. Default: 0.
        attn_drop_rate (float, optional): Attention dropout rate. Default: 0.
        drop_path_rate (float, optional): Stochastic depth rate. Default: 0.
        act_cfg (dict, optional): The config dict of activation function.
            Default: dict(type='GELU').
        norm_cfg (dict, optional): The config dict of normalization.
            Default: dict(type='LN').
        with_cp (bool, optional): Use checkpoint or not. Using checkpoint
            will save some memory while slowing down the training speed.
            Default: False.
        init_cfg (dict | list | None, optional): The init config.
            Default: None.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 feedforward_channels,
                 window_size=7,
                 shift=False,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),
                 with_cp=False,
                 init_cfg=None):

        super(SwinBlock, self).__init__()

        self.shift = shift
        self.init_cfg = init_cfg
        self.with_cp = with_cp
        self.num_heads = num_heads

        self.norm1 = build_norm_layer(norm_cfg, embed_dims)[1]
        self.attn = ShiftWindowMSA(
            embed_dims=embed_dims,
            num_heads=num_heads,
            window_size=window_size,
            shift_size=window_size // 2 if shift else 0,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop_rate=attn_drop_rate,
            proj_drop_rate=drop_rate,
            dropout_layer=dict(type='DropPath', drop_prob=drop_path_rate),
            init_cfg=None)

        self.norm2 = build_norm_layer(norm_cfg, embed_dims)[1]
        self.ffn = FFN(
            embed_dims=embed_dims,
            feedforward_channels=feedforward_channels,
            num_fcs=2,
            ffn_drop=drop_rate,
            dropout_layer=dict(type='DropPath', drop_prob=drop_path_rate),
            act_cfg=act_cfg,
            add_identity=True,
            init_cfg=None)

    def forward(self, x, hw_shape, epoch, decay_factor):

        def _inner_forward(x):
            identity = x
            x = self.norm1(x)
            x, consistency_loss = self.attn(x, hw_shape, epoch, decay_factor)

            x = x + identity

            identity = x
            x = self.norm2(x)
            x = self.ffn(x, identity=identity)

            return x, consistency_loss

        if self.with_cp and x.requires_grad:
            x = cp.checkpoint(_inner_forward, x)
            return x
        else:
            x, consistency_loss = _inner_forward(x)
            return x, consistency_loss


class SwinBlockSequence(BaseModule):
    """Implements one stage in Swin Transformer.

    Args:
        embed_dims (int): The feature dimension.
        num_heads (int): Parallel attention heads.
        feedforward_channels (int): The hidden dimension for FFNs.
        depth (int): The number of blocks in this stage.
        window_size (int, optional): The local window scale. Default: 7.
        qkv_bias (bool, optional): enable bias for qkv if True. Default: True.
        qk_scale (float | None, optional): Override default qk scale of
            head_dim ** -0.5 if set. Default: None.
        drop_rate (float, optional): Dropout rate. Default: 0.
        attn_drop_rate (float, optional): Attention dropout rate. Default: 0.
        drop_path_rate (float | list[float], optional): Stochastic depth
            rate. Default: 0.
        downsample (BaseModule | None, optional): The downsample operation
            module. Default: None.
        act_cfg (dict, optional): The config dict of activation function.
            Default: dict(type='GELU').
        norm_cfg (dict, optional): The config dict of normalization.
            Default: dict(type='LN').
        with_cp (bool, optional): Use checkpoint or not. Using checkpoint
            will save some memory while slowing down the training speed.
            Default: False.
        init_cfg (dict | list | None, optional): The init config.
            Default: None.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 feedforward_channels,
                 depth,
                 window_size=7,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 downsample=None,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),
                 with_cp=False,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)

        if isinstance(drop_path_rate, list):
            drop_path_rates = drop_path_rate
            assert len(drop_path_rates) == depth
        else:
            drop_path_rates = [deepcopy(drop_path_rate) for _ in range(depth)]

        self.blocks = ModuleList()
        for i in range(depth):
            block = SwinBlock(
                embed_dims=embed_dims,
                num_heads=num_heads,
                feedforward_channels=feedforward_channels,
                window_size=window_size,
                shift=False if i % 2 == 0 else True,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop_rate=drop_rate,
                attn_drop_rate=attn_drop_rate,
                drop_path_rate=drop_path_rates[i],
                act_cfg=act_cfg,
                norm_cfg=norm_cfg,
                with_cp=with_cp,
                init_cfg=None)
            self.blocks.append(block)

        self.downsample = downsample

    def forward(self, x, hw_shape, epoch, decay_factor):
        consis_loss = []
        for block in self.blocks:
            x, consistency_loss = block(x, hw_shape, epoch, decay_factor)
            if consistency_loss is not None:
                consis_loss.append(consistency_loss)

        if self.downsample:
            x_down, down_hw_shape = self.downsample(x, hw_shape)
            return x_down, down_hw_shape, x, hw_shape, consis_loss
        else:
            return x, hw_shape, x, hw_shape, consis_loss


@MODELS.register_module()
class SwinTransformer(BaseModule):
    """ Swin Transformer
    A PyTorch implement of : `Swin Transformer:
    Hierarchical Vision Transformer using Shifted Windows`  -
        https://arxiv.org/abs/2103.14030

    Inspiration from
    https://github.com/microsoft/Swin-Transformer

    Args:
        pretrain_img_size (int | tuple[int]): The size of input image when
            pretrain. Defaults: 224.
        in_channels (int): The num of input channels.
            Defaults: 3.
        embed_dims (int): The feature dimension. Default: 96.
        patch_size (int | tuple[int]): Patch size. Default: 4.
        window_size (int): Window size. Default: 7.
        mlp_ratio (int): Ratio of mlp hidden dim to embedding dim.
            Default: 4.
        depths (tuple[int]): Depths of each Swin Transformer stage.
            Default: (2, 2, 6, 2).
        num_heads (tuple[int]): Parallel attention heads of each Swin
            Transformer stage. Default: (3, 6, 12, 24).
        strides (tuple[int]): The patch merging or patch embedding stride of
            each Swin Transformer stage. (In swin, we set kernel size equal to
            stride.) Default: (4, 2, 2, 2).
        out_indices (tuple[int]): Output from which stages.
            Default: (0, 1, 2, 3).
        qkv_bias (bool, optional): If True, add a learnable bias to query, key,
            value. Default: True
        qk_scale (float | None, optional): Override default qk scale of
            head_dim ** -0.5 if set. Default: None.
        patch_norm (bool): If add a norm layer for patch embed and patch
            merging. Default: True.
        drop_rate (float): Dropout rate. Defaults: 0.
        attn_drop_rate (float): Attention dropout rate. Default: 0.
        drop_path_rate (float): Stochastic depth rate. Defaults: 0.1.
        use_abs_pos_embed (bool): If True, add absolute position embedding to
            the patch embedding. Defaults: False.
        act_cfg (dict): Config dict for activation layer.
            Default: dict(type='GELU').
        norm_cfg (dict): Config dict for normalization layer at
            output of backone. Defaults: dict(type='LN').
        with_cp (bool, optional): Use checkpoint or not. Using checkpoint
            will save some memory while slowing down the training speed.
            Default: False.
        pretrained (str, optional): model pretrained path. Default: None.
        convert_weights (bool): The flag indicates whether the
            pre-trained model is from the original repo. We may need
            to convert some keys to make it compatible.
            Default: False.
        frozen_stages (int): Stages to be frozen (stop grad and set eval mode).
            Default: -1 (-1 means not freezing any parameters).
        init_cfg (dict, optional): The Config for initialization.
            Defaults to None.
    """

    def __init__(self,
                 pretrain_img_size=224,
                 in_channels=3,
                 embed_dims=96,
                 consis_loss_weight=0.1,
                 decay_factor=0.97,
                 patch_size=4,
                 window_size=7,
                 mlp_ratio=4,
                 depths=(2, 2, 6, 2),
                 num_heads=(3, 6, 12, 24),
                 strides=(4, 2, 2, 2),
                 out_indices=(0, 1, 2, 3),
                 qkv_bias=True,
                 qk_scale=None,
                 patch_norm=True,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.1,
                 use_abs_pos_embed=False,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),
                 with_cp=False,
                 pretrained=None,
                 convert_weights=False,
                 frozen_stages=-1,
                 init_cfg=None):
        # self.epoch = 10
        self.consis_loss_weight = consis_loss_weight
        self.decay_factor = decay_factor
        self.convert_weights = convert_weights
        self.frozen_stages = frozen_stages

        if isinstance(pretrain_img_size, int):
            pretrain_img_size = to_2tuple(pretrain_img_size)
        elif isinstance(pretrain_img_size, tuple):
            if len(pretrain_img_size) == 1:
                pretrain_img_size = to_2tuple(pretrain_img_size[0])
            assert len(pretrain_img_size) == 2, \
                f'The size of image should have length 1 or 2, ' \
                f'but got {len(pretrain_img_size)}'

        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be specified at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is None:
            self.init_cfg = init_cfg
        else:
            raise TypeError('pretrained must be a str or None')

        super(SwinTransformer, self).__init__(init_cfg=init_cfg)

        num_layers = len(depths)
        self.out_indices = out_indices
        self.use_abs_pos_embed = use_abs_pos_embed

        assert strides[0] == patch_size, 'Use non-overlapping patch embed.'

        # proved to be useless and high computational cost
        # if self.use_dehaze:
        #     self.patch_embed = Patch_Dehaze_Embed(
        #         in_channels=in_channels,
        #         embed_dims=embed_dims,
        #         conv_type='Conv2d',
        #         kernel_size=patch_size,
        #         stride=strides[0],
        #         norm_cfg=norm_cfg if patch_norm else None,
        #         init_cfg=None)
        # else:
        #     self.patch_embed = PatchEmbed(
        #         in_channels=in_channels,
        #         embed_dims=embed_dims,
        #         conv_type='Conv2d',
        #         kernel_size=patch_size,
        #         stride=strides[0],
        #         norm_cfg=norm_cfg if patch_norm else None,
        #         init_cfg=None)

        self.patch_embed = PatchEmbed(
            in_channels=in_channels,
            embed_dims=embed_dims,
            conv_type='Conv2d',
            kernel_size=patch_size,
            stride=strides[0],
            norm_cfg=norm_cfg if patch_norm else None,
            init_cfg=None)

        if self.use_abs_pos_embed:
            patch_row = pretrain_img_size[0] // patch_size
            patch_col = pretrain_img_size[1] // patch_size
            num_patches = patch_row * patch_col
            self.absolute_pos_embed = nn.Parameter(
                torch.zeros((1, num_patches, embed_dims)))

        self.drop_after_pos = nn.Dropout(p=drop_rate)

        # set stochastic depth decay rule
        total_depth = sum(depths)
        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, total_depth)
        ]

        self.stages = ModuleList()
        in_channels = embed_dims
        for i in range(num_layers):
            if i < num_layers - 1:
                downsample = PatchMerging(
                    in_channels=in_channels,
                    out_channels=2 * in_channels,
                    stride=strides[i + 1],
                    norm_cfg=norm_cfg if patch_norm else None,
                    init_cfg=None)
            else:
                downsample = None

            stage = SwinBlockSequence(
                embed_dims=in_channels,
                num_heads=num_heads[i],
                feedforward_channels=mlp_ratio * in_channels,
                depth=depths[i],
                window_size=window_size,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop_rate=drop_rate,
                attn_drop_rate=attn_drop_rate,
                drop_path_rate=dpr[sum(depths[:i]):sum(depths[:i + 1])],
                downsample=downsample,
                act_cfg=act_cfg,
                norm_cfg=norm_cfg,
                with_cp=with_cp,
                init_cfg=None)
            self.stages.append(stage)
            if downsample:
                in_channels = downsample.out_channels

        self.num_features = [int(embed_dims * 2**i) for i in range(num_layers)]
        # Add a norm layer for each output
        for i in out_indices:
            layer = build_norm_layer(norm_cfg, self.num_features[i])[1]
            layer_name = f'norm{i}'
            self.add_module(layer_name, layer)

    def train(self, mode=True):
        """Convert the model into training mode while keep layers freezed."""
        super(SwinTransformer, self).train(mode)
        self._freeze_stages()

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            self.patch_embed.eval()
            for param in self.patch_embed.parameters():
                param.requires_grad = False
            if self.use_abs_pos_embed:
                self.absolute_pos_embed.requires_grad = False
            self.drop_after_pos.eval()

        for i in range(1, self.frozen_stages + 1):

            if (i - 1) in self.out_indices:
                norm_layer = getattr(self, f'norm{i-1}')
                norm_layer.eval()
                for param in norm_layer.parameters():
                    param.requires_grad = False

            m = self.stages[i - 1]
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

    def init_weights(self):
        logger = MMLogger.get_current_instance()
        if self.init_cfg is None:
            logger.warn(f'No pre-trained weights for '
                        f'{self.__class__.__name__}, '
                        f'training start from scratch')
            if self.use_abs_pos_embed:
                trunc_normal_(self.absolute_pos_embed, std=0.02)
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    trunc_normal_init(m, std=.02, bias=0.)
                elif isinstance(m, nn.LayerNorm):
                    constant_init(m, 1.0)
        else:
            assert 'checkpoint' in self.init_cfg, f'Only support ' \
                                                  f'specify `Pretrained` in ' \
                                                  f'`init_cfg` in ' \
                                                  f'{self.__class__.__name__} '
            ckpt = CheckpointLoader.load_checkpoint(
                self.init_cfg.checkpoint, logger=logger, map_location='cpu')
            if 'state_dict' in ckpt:
                _state_dict = ckpt['state_dict']
            elif 'model' in ckpt:
                _state_dict = ckpt['model']
            else:
                _state_dict = ckpt
            if self.convert_weights:
                # supported loading weight from original repo,
                _state_dict = swin_converter(_state_dict)

            state_dict = OrderedDict()
            for k, v in _state_dict.items():
                if k.startswith('backbone.'):
                    state_dict[k[9:]] = v

            # strip prefix of state_dict
            if list(state_dict.keys())[0].startswith('module.'):
                state_dict = {k[7:]: v for k, v in state_dict.items()}

            # reshape absolute position embedding
            if state_dict.get('absolute_pos_embed') is not None:
                absolute_pos_embed = state_dict['absolute_pos_embed']
                N1, L, C1 = absolute_pos_embed.size()
                N2, C2, H, W = self.absolute_pos_embed.size()
                if N1 != N2 or C1 != C2 or L != H * W:
                    logger.warning('Error in loading absolute_pos_embed, pass')
                else:
                    state_dict['absolute_pos_embed'] = absolute_pos_embed.view(
                        N2, H, W, C2).permute(0, 3, 1, 2).contiguous()

            # interpolate position bias table if needed
            relative_position_bias_table_keys = [
                k for k in state_dict.keys()
                if 'relative_position_bias_table' in k
            ]
            for table_key in relative_position_bias_table_keys:
                table_pretrained = state_dict[table_key]
                table_current = self.state_dict()[table_key]
                L1, nH1 = table_pretrained.size()
                L2, nH2 = table_current.size()
                if nH1 != nH2:
                    logger.warning(f'Error in loading {table_key}, pass')
                elif L1 != L2:
                    S1 = int(L1**0.5)
                    S2 = int(L2**0.5)
                    table_pretrained_resized = F.interpolate(
                        table_pretrained.permute(1, 0).reshape(1, nH1, S1, S1),
                        size=(S2, S2),
                        mode='bicubic')
                    state_dict[table_key] = table_pretrained_resized.view(
                        nH2, L2).permute(1, 0).contiguous()

            # load state_dict
            self.load_state_dict(state_dict, False)

    def forward(self, x):
        x, hw_shape = self.patch_embed(x)
        epoch = self.epoch + 1

        if self.use_abs_pos_embed:
            x = x + self.absolute_pos_embed
        x = self.drop_after_pos(x)

        outs = []
        consis_loss = []
        for i, stage in enumerate(self.stages):
            x, hw_shape, out, out_hw_shape, consistency_loss = stage(x, hw_shape, epoch, self.decay_factor)
            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                out = norm_layer(out)
                out = out.view(-1, *out_hw_shape,
                               self.num_features[i]).permute(0, 3, 1,
                                                             2).contiguous()
                outs.append(out)

            if len(consistency_loss) == 1:
                consis_loss.append(self.consis_loss_weight * consistency_loss[0])

        return outs, consis_loss


def swin_converter(ckpt):

    new_ckpt = OrderedDict()

    def correct_unfold_reduction_order(x):
        out_channel, in_channel = x.shape
        x = x.reshape(out_channel, 4, in_channel // 4)
        x = x[:, [0, 2, 1, 3], :].transpose(1,
                                            2).reshape(out_channel, in_channel)
        return x

    def correct_unfold_norm_order(x):
        in_channel = x.shape[0]
        x = x.reshape(4, in_channel // 4)
        x = x[[0, 2, 1, 3], :].transpose(0, 1).reshape(in_channel)
        return x

    for k, v in ckpt.items():
        if k.startswith('head'):
            continue
        elif k.startswith('layers'):
            new_v = v
            if 'attn.' in k:
                new_k = k.replace('attn.', 'attn.w_msa.')
            elif 'mlp.' in k:
                if 'mlp.fc1.' in k:
                    new_k = k.replace('mlp.fc1.', 'ffn.layers.0.0.')
                elif 'mlp.fc2.' in k:
                    new_k = k.replace('mlp.fc2.', 'ffn.layers.1.')
                else:
                    new_k = k.replace('mlp.', 'ffn.')
            elif 'downsample' in k:
                new_k = k
                if 'reduction.' in k:
                    new_v = correct_unfold_reduction_order(v)
                elif 'norm.' in k:
                    new_v = correct_unfold_norm_order(v)
            else:
                new_k = k
            new_k = new_k.replace('layers', 'stages', 1)
        elif k.startswith('patch_embed'):
            new_v = v
            if 'proj' in k:
                new_k = k.replace('proj', 'projection')
            else:
                new_k = k
        else:
            new_v = v
            new_k = k

        new_ckpt['backbone.' + new_k] = new_v

    return new_ckpt
