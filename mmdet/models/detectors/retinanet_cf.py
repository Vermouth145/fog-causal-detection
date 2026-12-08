# Copyright (c) OpenMMLab. All rights reserved.
from mmdet.registry import MODELS
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from mmdet.structures import OptSampleList, SampleList
from .single_stage import SingleStageDetector
from torch import Tensor
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..components.cbamx import CBAMVOID, CBAMX
from ..components.defog_friendly import FogFriend, FogFusAdd

from typing import List, Tuple, Union

class BADehaze(nn.Module):
    def __init__(self):
        super(BADehaze, self).__init__()
        self.b = 1
        self.initial_conv = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.ReLU(inplace=True)
        )

        self.column1 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.ReLU(inplace=True)
        )

        self.column2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=2, dilation=2),
            nn.ReLU(inplace=True)
        )

        self.column3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=2, dilation=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=2, dilation=2),
            nn.ReLU(inplace=True)
        )

        self.agg_conv = nn.Sequential(
            nn.Conv2d(64 * 3, 64, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 3, kernel_size=1, stride=1, padding=0, dilation=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x_tmp = self.initial_conv(x)
        x1 = self.column1(x_tmp)
        x2 = self.column2(x_tmp)
        x3 = self.column3(x_tmp)
        x_cat = torch.cat([x1, x2, x3], dim=1)
        w = self.agg_conv(x_cat)

        output = w * x - w + self.b

        return output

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


@MODELS.register_module()
class RetinaNet_CF(SingleStageDetector):
    """Implementation of `RetinaNet <https://arxiv.org/abs/1708.02002>`_"""

    def __init__(self,
                 backbone: ConfigType,
                 neck: ConfigType,
                 bbox_head: ConfigType,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg)

        self.aod_net = AODNet()


        # self.att = nn.ModuleList([CBAMVOID(), CBAMVOID(), CBAMVOID(), CBAMVOID()])
        # self.att = nn.ModuleList([CBAMX_DEEP(256, 256), CBAMX_DEEP(512, 512), CBAMX_DEEP(1024, 1024), CBAMVOID()])

        self.fues = nn.ModuleList([FogFriend(256), FogFriend(512), FogFriend(1024), FogFusAdd()])
        # self.fues = nn.ModuleList([FogFriend(256), FogFriend(512), FogFriend(1024), FogFriend(2048)])

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
                These should usually be mean centered and std scaled.
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components.
        """
        x, consis_loss = self.extract_feat(batch_inputs)
        losses = self.bbox_head.loss(x, batch_data_samples)
        losses['loss_cons'] = consis_loss
        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (List[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            rescale (bool): Whether to rescale the results.
                Defaults to True.

        Returns:
            list[:obj:`DetDataSample`]: Detection results of the
            input images. Each DetDataSample usually contain
            'pred_instances'. And the ``pred_instances`` usually
            contains following keys.

                - scores (Tensor): Classification scores, has a shape
                    (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                    (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 4),
                    the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        x, consistency = self.extract_feat(batch_inputs)
        results_list = self.bbox_head.predict(
            x, batch_data_samples, rescale=rescale)
        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.

         Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): Each item contains
                the meta information of each image and corresponding
                annotations.

        Returns:
            tuple[list]: A tuple of features from ``bbox_head`` forward.
        """
        x = self.extract_feat(batch_inputs)
        results = self.bbox_head.forward(x)
        return results

    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor]:
        """Extract features.

        Args:
            batch_inputs (Tensor): Image tensor with shape (N, C, H ,W).

        Returns:
            tuple[Tensor]: Multi-level features that may have
            different resolutions.
        """
        if batch_inputs.dim() == 5:
            batch_inputs_dehaze = self.aod_net(batch_inputs[0])
            batch_inputs_mask= batch_inputs[2] / 255
            if batch_inputs_mask.dim() == 3:
                batch_inputs_mask = batch_inputs_mask.unsqueeze(1)
            batch_inputs_mask = batch_inputs_mask.expand_as(batch_inputs_dehaze)

            # 定义前景、背景权重
            w_fg = 0.7
            w_bg = 0.3

            weights = batch_inputs_mask * w_fg + (1 - batch_inputs_mask) * w_bg  # [B,C,H,W]

            # 计算加权 MSE
            eps = 1e-6
            num = torch.sum(((batch_inputs_dehaze - batch_inputs[1]) ** 2) * weights)
            den = torch.sum(weights) + eps
            weighted_mse = num / den
            consis_loss = weighted_mse

            f_deh = self.backbone(batch_inputs_dehaze)
            f_hazy = self.backbone(batch_inputs[0])

            fuse_lists = []

            # fusion method of BAD-Net
            # shape = batch_inputs[0].shape[2:]
            for idx in range(4):
                fuse_lists.append(self.fues[idx](f_deh[idx], f_hazy[idx]))

            # x, consis_loss = self.backbone(batch_inputs)
            if self.with_neck:
                x = self.neck(fuse_lists)

        else:
            batch_inputs_dehaze = self.aod_net(batch_inputs)

            f_deh = self.backbone(batch_inputs_dehaze)
            f_hazy = self.backbone(batch_inputs)

            fuse_lists = []

            # fusion method of BAD-Net
            # shape = batch_inputs[0].shape[2:]
            for idx in range(4):
                    fuse_lists.append(self.fues[idx](f_deh[idx], f_hazy[idx]))

            # x, consis_loss = self.backbone(batch_inputs)
            if self.with_neck:
                x = self.neck(fuse_lists)
                consis_loss = None

        return x, consis_loss

    def set_epoch(self, epoch):
        self.backbone.epoch = epoch


@MODELS.register_module()
class RetinaNet_CFL2(SingleStageDetector):
    """Implementation of `RetinaNet <https://arxiv.org/abs/1708.02002>`_"""

    def __init__(self,
                 backbone: ConfigType,
                 neck: ConfigType,
                 bbox_head: ConfigType,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg)

        self.aod_net = AODNet()

        # self.att = nn.ModuleList([CBAMVOID(), CBAMVOID(), CBAMVOID(), CBAMVOID()])
        # self.att = nn.ModuleList([CBAMX_DEEP(256, 256), CBAMX_DEEP(512, 512), CBAMX_DEEP(1024, 1024), CBAMVOID()])

        self.fues = nn.ModuleList([FogFriend(256), FogFriend(512), FogFriend(1024), FogFusAdd()])

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
                These should usually be mean centered and std scaled.
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components.
        """
        x, consis_loss = self.extract_feat(batch_inputs)
        losses = self.bbox_head.loss(x, batch_data_samples)
        losses['loss_cons'] = consis_loss
        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (List[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            rescale (bool): Whether to rescale the results.
                Defaults to True.

        Returns:
            list[:obj:`DetDataSample`]: Detection results of the
            input images. Each DetDataSample usually contain
            'pred_instances'. And the ``pred_instances`` usually
            contains following keys.

                - scores (Tensor): Classification scores, has a shape
                    (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                    (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 4),
                    the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        x, consistency = self.extract_feat(batch_inputs)
        results_list = self.bbox_head.predict(
            x, batch_data_samples, rescale=rescale)
        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.

         Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): Each item contains
                the meta information of each image and corresponding
                annotations.

        Returns:
            tuple[list]: A tuple of features from ``bbox_head`` forward.
        """
        x = self.extract_feat(batch_inputs)
        results = self.bbox_head.forward(x)
        return results

    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor]:
        """Extract features.

        Args:
            batch_inputs (Tensor): Image tensor with shape (N, C, H ,W).

        Returns:
            tuple[Tensor]: Multi-level features that may have
            different resolutions.
        """
        if batch_inputs.dim() == 5:
            batch_inputs_dehaze = self.aod_net(batch_inputs[0])

            consis_loss = F.mse_loss(batch_inputs_dehaze, batch_inputs[1])

            f_deh = self.backbone(batch_inputs_dehaze)
            f_hazy = self.backbone(batch_inputs[0])

            fuse_lists = []

            # fusion method of BAD-Net
            # shape = batch_inputs[0].shape[2:]
            for idx in range(4):
                fuse_lists.append(self.fues[idx](f_deh[idx], f_hazy[idx]))

            # x, consis_loss = self.backbone(batch_inputs)
            if self.with_neck:
                x = self.neck(fuse_lists)

        else:
            batch_inputs_dehaze = self.aod_net(batch_inputs)

            f_deh = self.backbone(batch_inputs_dehaze)
            f_hazy = self.backbone(batch_inputs)

            fuse_lists = []

            # fusion method of BAD-Net
            # shape = batch_inputs[0].shape[2:]
            for idx in range(4):
                    fuse_lists.append(self.fues[idx](f_deh[idx], f_hazy[idx]))

            # x, consis_loss = self.backbone(batch_inputs)
            if self.with_neck:
                x = self.neck(fuse_lists)
                consis_loss = None

        return x, consis_loss

    def set_epoch(self, epoch):
        self.backbone.epoch = epoch


@MODELS.register_module()
class RetinaNet_CFNL(SingleStageDetector):
    """Implementation of `RetinaNet <https://arxiv.org/abs/1708.02002>`_"""

    def __init__(self,
                 backbone: ConfigType,
                 neck: ConfigType,
                 bbox_head: ConfigType,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg)

        # self.aod_net = AODNet()
        self.aod_net = BADehaze()

        # self.att = nn.ModuleList([CBAMVOID(), CBAMVOID(), CBAMVOID(), CBAMVOID()])
        # self.att = nn.ModuleList([CBAMX_DEEP(256, 256), CBAMX_DEEP(512, 512), CBAMX_DEEP(1024, 1024), CBAMVOID()])

        # self.fues = nn.ModuleList([FogFriend(256), FogFriend(512), FogFriend(1024), FogFusAdd()])
        self.fues = nn.ModuleList([FogFriend(256), FogFriend(512), FogFriend(1024), FogFriend(2048)])

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
                These should usually be mean centered and std scaled.
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components.
        """
        x, consis_loss = self.extract_feat(batch_inputs)
        losses = self.bbox_head.loss(x, batch_data_samples)
        losses['loss_cons'] = consis_loss
        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (List[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            rescale (bool): Whether to rescale the results.
                Defaults to True.

        Returns:
            list[:obj:`DetDataSample`]: Detection results of the
            input images. Each DetDataSample usually contain
            'pred_instances'. And the ``pred_instances`` usually
            contains following keys.

                - scores (Tensor): Classification scores, has a shape
                    (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                    (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 4),
                    the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        x, consistency = self.extract_feat(batch_inputs)
        results_list = self.bbox_head.predict(
            x, batch_data_samples, rescale=rescale)
        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.

         Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): Each item contains
                the meta information of each image and corresponding
                annotations.

        Returns:
            tuple[list]: A tuple of features from ``bbox_head`` forward.
        """
        x = self.extract_feat(batch_inputs)
        results = self.bbox_head.forward(x)
        return results

    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor]:
        """Extract features.

        Args:
            batch_inputs (Tensor): Image tensor with shape (N, C, H ,W).

        Returns:
            tuple[Tensor]: Multi-level features that may have
            different resolutions.
        """
        if batch_inputs.dim() == 5:
            batch_inputs_dehaze = self.aod_net(batch_inputs[0])

            consis_loss = torch.zeros(1)

            f_deh = self.backbone(batch_inputs_dehaze)
            f_hazy = self.backbone(batch_inputs[0])

            fuse_lists = []

            # fusion method of BAD-Net
            # shape = batch_inputs[0].shape[2:]
            for idx in range(4):
                fuse_lists.append(self.fues[idx](f_deh[idx], f_hazy[idx]))

            # x, consis_loss = self.backbone(batch_inputs)
            if self.with_neck:
                x = self.neck(fuse_lists)

        else:
            batch_inputs_dehaze = self.aod_net(batch_inputs)

            f_deh = self.backbone(batch_inputs_dehaze)
            f_hazy = self.backbone(batch_inputs)

            fuse_lists = []

            # fusion method of BAD-Net
            # shape = batch_inputs[0].shape[2:]
            for idx in range(4):
                fuse_lists.append(self.fues[idx](f_deh[idx], f_hazy[idx]))

            # x, consis_loss = self.backbone(batch_inputs)
            if self.with_neck:
                x = self.neck(fuse_lists)
                consis_loss = torch.zeros(1)

        return x, consis_loss

    def set_epoch(self, epoch):
        self.backbone.epoch = epoch


@MODELS.register_module()
class RetinaNet_CFCP(SingleStageDetector):
    """Implementation of `RetinaNet <https://arxiv.org/abs/1708.02002>`_"""

    def __init__(self,
                 backbone: ConfigType,
                 neck: ConfigType,
                 bbox_head: ConfigType,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg)

        self.aod_net = AODNet()

        # self.att = nn.ModuleList([CBAMVOID(), CBAMVOID(), CBAMVOID(), CBAMVOID()])
        # self.att = nn.ModuleList([CBAMX_DEEP(256, 256), CBAMX_DEEP(512, 512), CBAMX_DEEP(1024, 1024), CBAMVOID()])

        # self.fues = nn.ModuleList([FogFriend(256), FogFriend(512), FogFriend(1024), FogFusAdd()])
        self.fues = nn.ModuleList([FogFriend(256), FogFriend(512), FogFriend(1024), FogFriend(2048)])

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
                These should usually be mean centered and std scaled.
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components.
        """
        x, consis_loss = self.extract_feat(batch_inputs)
        losses = self.bbox_head.loss(x, batch_data_samples)
        losses['loss_cons'] = consis_loss
        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (List[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            rescale (bool): Whether to rescale the results.
                Defaults to True.

        Returns:
            list[:obj:`DetDataSample`]: Detection results of the
            input images. Each DetDataSample usually contain
            'pred_instances'. And the ``pred_instances`` usually
            contains following keys.

                - scores (Tensor): Classification scores, has a shape
                    (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                    (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 4),
                    the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        x, consistency = self.extract_feat(batch_inputs)
        results_list = self.bbox_head.predict(
            x, batch_data_samples, rescale=rescale)
        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.

         Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): Each item contains
                the meta information of each image and corresponding
                annotations.

        Returns:
            tuple[list]: A tuple of features from ``bbox_head`` forward.
        """
        x = self.extract_feat(batch_inputs)
        results = self.bbox_head.forward(x)
        return results

    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor]:
        """Extract features.

        Args:
            batch_inputs (Tensor): Image tensor with shape (N, C, H ,W).

        Returns:
            tuple[Tensor]: Multi-level features that may have
            different resolutions.
        """
        if batch_inputs.dim() == 5:
            batch_inputs_dehaze = self.aod_net(batch_inputs[0])

            consis_loss = torch.zeros(1)

            f_deh = self.backbone(batch_inputs_dehaze)
            f_hazy = self.backbone(batch_inputs[0])

            fuse_lists = []

            # fusion method of BAD-Net
            # shape = batch_inputs[0].shape[2:]
            for idx in range(4):
                fuse_lists.append(self.fues[idx](f_deh[idx], f_hazy[idx]))

            # x, consis_loss = self.backbone(batch_inputs)
            if self.with_neck:
                x = self.neck(fuse_lists)

        else:
            batch_inputs_dehaze = self.aod_net(batch_inputs)

            f_deh = self.backbone(batch_inputs_dehaze)
            f_hazy = self.backbone(batch_inputs)

            fuse_lists = []

            # fusion method of BAD-Net
            # shape = batch_inputs[0].shape[2:]
            for idx in range(4):
                    fuse_lists.append(self.fues[idx](f_deh[idx], f_hazy[idx]))

            # x, consis_loss = self.backbone(batch_inputs)
            if self.with_neck:
                x = self.neck(fuse_lists)
                consis_loss = None

        return x, consis_loss

    def set_epoch(self, epoch):
        self.backbone.epoch = epoch