# Copyright (c) OpenMMLab. All rights reserved.
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from mmcv.cnn import ConvModule
from mmengine.config import ConfigDict
from torch import Tensor

from mmdet.registry import MODELS
from .bbox_head import BBoxHead


def _load_simple_confounder(conf, num_classes):
    """Load a per-class single-vector confounder dictionary.

    Support two on-disk formats:
      - legacy:  dict[class_id -> Tensor[D]]  (one mean vector per class)
      - new:     dict with key 'prototypes' -> dict[class_id -> Tensor[K, D]]
                 (optionally also 'proto_counts'/'class_counts'/'proto_prior')

    For the new format, the K prototypes of each class are averaged into a
    single [D] vector, keeping the 'one confounder per class' semantics used
    by DVC-Net / ICASSP-style intervention.

    Returns:
        proto: Tensor [num_classes, D]
    """
    if isinstance(conf, dict) and 'prototypes' in conf \
            and isinstance(conf['prototypes'], dict):
        protos_dict = conf['prototypes']
    else:
        protos_dict = conf

    infer_D = None
    for v in protos_dict.values():
        if torch.is_tensor(v):
            t = v.float()
            if t.ndim == 1:
                infer_D = t.shape[0]
            elif t.ndim == 2:
                infer_D = t.shape[1]
            break
    if infer_D is None:
        raise RuntimeError(
            'Cannot infer confounder feature dim D from confounder file.')

    proto_list = []
    for c in range(num_classes):
        if c in protos_dict and torch.is_tensor(protos_dict[c]):
            t = protos_dict[c].float()
            if t.ndim == 2:
                t = t.mean(dim=0)
            assert t.ndim == 1, f'confounder vec of class {c} must be 1D, ' \
                                f'got shape {tuple(t.shape)}'
            if t.shape[0] != infer_D:
                raise RuntimeError(
                    f'confounder dim mismatch for class {c}: '
                    f'{t.shape[0]} vs {infer_D}')
            proto_list.append(t)
        else:
            proto_list.append(torch.zeros(infer_D, dtype=torch.float32))

    return torch.stack(proto_list, dim=0)


@MODELS.register_module()
class ConvFCBBoxHead(BBoxHead):
    r"""More general bbox head, with shared conv and fc layers and two optional
    separated branches.

    .. code-block:: none

                                    /-> cls convs -> cls fcs -> cls
        shared convs -> shared fcs
                                    \-> reg convs -> reg fcs -> reg
    """  # noqa: W605

    def __init__(self,
                 num_shared_convs: int = 0,
                 num_shared_fcs: int = 0,
                 num_cls_convs: int = 0,
                 num_cls_fcs: int = 0,
                 num_reg_convs: int = 0,
                 num_reg_fcs: int = 0,
                 conv_out_channels: int = 256,
                 fc_out_channels: int = 1024,
                 conv_cfg: Optional[Union[dict, ConfigDict]] = None,
                 norm_cfg: Optional[Union[dict, ConfigDict]] = None,
                 init_cfg: Optional[Union[dict, ConfigDict]] = None,
                 *args,
                 **kwargs) -> None:
        super().__init__(*args, init_cfg=init_cfg, **kwargs)
        assert (num_shared_convs + num_shared_fcs + num_cls_convs +
                num_cls_fcs + num_reg_convs + num_reg_fcs > 0)
        if num_cls_convs > 0 or num_reg_convs > 0:
            assert num_shared_fcs == 0
        if not self.with_cls:
            assert num_cls_convs == 0 and num_cls_fcs == 0
        if not self.with_reg:
            assert num_reg_convs == 0 and num_reg_fcs == 0
        self.num_shared_convs = num_shared_convs
        self.num_shared_fcs = num_shared_fcs
        self.num_cls_convs = num_cls_convs
        self.num_cls_fcs = num_cls_fcs
        self.num_reg_convs = num_reg_convs
        self.num_reg_fcs = num_reg_fcs
        self.conv_out_channels = conv_out_channels
        self.fc_out_channels = fc_out_channels
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg

        # add shared convs and fcs
        self.shared_convs, self.shared_fcs, last_layer_dim = \
            self._add_conv_fc_branch(
                self.num_shared_convs, self.num_shared_fcs, self.in_channels,
                True)
        self.shared_out_channels = last_layer_dim

        # add cls specific branch
        self.cls_convs, self.cls_fcs, self.cls_last_dim = \
            self._add_conv_fc_branch(
                self.num_cls_convs, self.num_cls_fcs, self.shared_out_channels)

        # add reg specific branch
        self.reg_convs, self.reg_fcs, self.reg_last_dim = \
            self._add_conv_fc_branch(
                self.num_reg_convs, self.num_reg_fcs, self.shared_out_channels)

        if self.num_shared_fcs == 0 and not self.with_avg_pool:
            if self.num_cls_fcs == 0:
                self.cls_last_dim *= self.roi_feat_area
            if self.num_reg_fcs == 0:
                self.reg_last_dim *= self.roi_feat_area

        self.relu = nn.ReLU(inplace=True)
        # reconstruct fc_cls and fc_reg since input channels are changed
        if self.with_cls:
            if self.custom_cls_channels:
                cls_channels = self.loss_cls.get_cls_channels(self.num_classes)
            else:
                cls_channels = self.num_classes + 1
            cls_predictor_cfg_ = self.cls_predictor_cfg.copy()
            cls_predictor_cfg_.update(
                in_features=self.cls_last_dim, out_features=cls_channels)
            self.fc_cls = MODELS.build(cls_predictor_cfg_)
        if self.with_reg:
            box_dim = self.bbox_coder.encode_size
            out_dim_reg = box_dim if self.reg_class_agnostic else \
                box_dim * self.num_classes
            reg_predictor_cfg_ = self.reg_predictor_cfg.copy()
            if isinstance(reg_predictor_cfg_, (dict, ConfigDict)):
                reg_predictor_cfg_.update(
                    in_features=self.reg_last_dim, out_features=out_dim_reg)
            self.fc_reg = MODELS.build(reg_predictor_cfg_)

        if init_cfg is None:
            # when init_cfg is None,
            # It has been set to
            # [[dict(type='Normal', std=0.01, override=dict(name='fc_cls'))],
            #  [dict(type='Normal', std=0.001, override=dict(name='fc_reg'))]
            # after `super(ConvFCBBoxHead, self).__init__()`
            # we only need to append additional configuration
            # for `shared_fcs`, `cls_fcs` and `reg_fcs`
            self.init_cfg += [
                dict(
                    type='Xavier',
                    distribution='uniform',
                    override=[
                        dict(name='shared_fcs'),
                        dict(name='cls_fcs'),
                        dict(name='reg_fcs')
                    ])
            ]

    def _add_conv_fc_branch(self,
                            num_branch_convs: int,
                            num_branch_fcs: int,
                            in_channels: int,
                            is_shared: bool = False) -> tuple:
        """Add shared or separable branch.

        convs -> avg pool (optional) -> fcs
        """
        last_layer_dim = in_channels
        # add branch specific conv layers
        branch_convs = nn.ModuleList()
        if num_branch_convs > 0:
            for i in range(num_branch_convs):
                conv_in_channels = (
                    last_layer_dim if i == 0 else self.conv_out_channels)
                branch_convs.append(
                    ConvModule(
                        conv_in_channels,
                        self.conv_out_channels,
                        3,
                        padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg))
            last_layer_dim = self.conv_out_channels
        # add branch specific fc layers
        branch_fcs = nn.ModuleList()
        if num_branch_fcs > 0:
            # for shared branch, only consider self.with_avg_pool
            # for separated branches, also consider self.num_shared_fcs
            if (is_shared
                    or self.num_shared_fcs == 0) and not self.with_avg_pool:
                last_layer_dim *= self.roi_feat_area
            for i in range(num_branch_fcs):
                fc_in_channels = (
                    last_layer_dim if i == 0 else self.fc_out_channels)
                branch_fcs.append(
                    nn.Linear(fc_in_channels, self.fc_out_channels))
            last_layer_dim = self.fc_out_channels
        return branch_convs, branch_fcs, last_layer_dim

    def forward(self, x: Tuple[Tensor]) -> tuple:
        """Forward features from the upstream network.

        Args:
            x (tuple[Tensor]): Features from the upstream network, each is
                a 4D-tensor.

        Returns:
            tuple: A tuple of classification scores and bbox prediction.

                - cls_score (Tensor): Classification scores for all \
                    scale levels, each is a 4D-tensor, the channels number \
                    is num_base_priors * num_classes.
                - bbox_pred (Tensor): Box energies / deltas for all \
                    scale levels, each is a 4D-tensor, the channels number \
                    is num_base_priors * 4.
        """
        # shared part
        if self.num_shared_convs > 0:
            for conv in self.shared_convs:
                x = conv(x)

        if self.num_shared_fcs > 0:
            if self.with_avg_pool:
                x = self.avg_pool(x)

            x = x.flatten(1)

            for fc in self.shared_fcs:
                x = self.relu(fc(x))
        # separate branches
        x_cls = x
        x_reg = x

        for conv in self.cls_convs:
            x_cls = conv(x_cls)
        if x_cls.dim() > 2:
            if self.with_avg_pool:
                x_cls = self.avg_pool(x_cls)
            x_cls = x_cls.flatten(1)
        for fc in self.cls_fcs:
            x_cls = self.relu(fc(x_cls))

        for conv in self.reg_convs:
            x_reg = conv(x_reg)
        if x_reg.dim() > 2:
            if self.with_avg_pool:
                x_reg = self.avg_pool(x_reg)
            x_reg = x_reg.flatten(1)
        for fc in self.reg_fcs:
            x_reg = self.relu(fc(x_reg))

        cls_score = self.fc_cls(x_cls) if self.with_cls else None
        bbox_pred = self.fc_reg(x_reg) if self.with_reg else None
        return cls_score, bbox_pred


@MODELS.register_module()
class Shared2FCBBoxHead(ConvFCBBoxHead):

    def __init__(self, fc_out_channels: int = 1024, *args, **kwargs) -> None:
        super().__init__(
            num_shared_convs=0,
            num_shared_fcs=2,
            num_cls_convs=0,
            num_cls_fcs=0,
            num_reg_convs=0,
            num_reg_fcs=0,
            fc_out_channels=fc_out_channels,
            *args,
            **kwargs)


@MODELS.register_module()
class Shared2FCBBoxHead_SimpleIntervention(BBoxHead):
    def __init__(self,
                 num_shared_convs: int = 0,
                 num_shared_fcs: int = 2,
                 num_cls_convs: int = 0,
                 num_cls_fcs: int = 0,
                 num_reg_convs: int = 0,
                 num_reg_fcs: int = 0,
                 conv_out_channels: int = 256,
                 fc_out_channels: int = 1024,
                 conv_cfg: Optional[Union[dict, ConfigDict]] = None,
                 norm_cfg: Optional[Union[dict, ConfigDict]] = None,
                 init_cfg: Optional[Union[dict, ConfigDict]] = None,
                 use_mediator=True,
                 confounder_path=None,
                 mediator_dim=1024,
                 *args,
                 **kwargs) -> None:
        super().__init__(*args, init_cfg=init_cfg, **kwargs)
        assert (num_shared_convs + num_shared_fcs + num_cls_convs +
                num_cls_fcs + num_reg_convs + num_reg_fcs > 0)
        if num_cls_convs > 0 or num_reg_convs > 0:
            assert num_shared_fcs == 0
        if not self.with_cls:
            assert num_cls_convs == 0 and num_cls_fcs == 0
        if not self.with_reg:
            assert num_reg_convs == 0 and num_reg_fcs == 0
        self.num_shared_convs = num_shared_convs
        self.num_shared_fcs = num_shared_fcs
        self.num_cls_convs = num_cls_convs
        self.num_cls_fcs = num_cls_fcs
        self.num_reg_convs = num_reg_convs
        self.num_reg_fcs = num_reg_fcs
        self.conv_out_channels = conv_out_channels
        self.fc_out_channels = fc_out_channels
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg

        # ================== Causal Mediator Intervention ==================
        self.use_mediator = use_mediator

        if self.use_mediator:
            assert confounder_path is not None

            conf = torch.load(confounder_path, map_location='cpu')
            num_classes = self.num_classes

            proto = _load_simple_confounder(conf, num_classes)  # [C, D]

            self.register_buffer('confounder_dict', proto)  # Z

            D = proto.shape[1]
            d = mediator_dim

            self.fc_x = nn.Linear(self.fc_out_channels, d, bias=False)  # RoI feat → query
            self.fc_z = nn.Linear(D, d, bias=False)                    # confounder → key
            self.fc_zv = nn.Linear(D, d, bias=False)                   # confounder → value

            self.mediator_dim = d

        # add shared convs and fcs
        self.shared_convs, self.shared_fcs, last_layer_dim = \
            self._add_conv_fc_branch(
                self.num_shared_convs, self.num_shared_fcs, self.in_channels,
                True)
        self.shared_out_channels = last_layer_dim

        # add cls specific branch
        self.cls_convs, self.cls_fcs, self.cls_last_dim = \
            self._add_conv_fc_branch(
                self.num_cls_convs, self.num_cls_fcs, self.shared_out_channels)

        # add reg specific branch
        self.reg_convs, self.reg_fcs, self.reg_last_dim = \
            self._add_conv_fc_branch(
                self.num_reg_convs, self.num_reg_fcs, self.shared_out_channels)

        if self.num_shared_fcs == 0 and not self.with_avg_pool:
            if self.num_cls_fcs == 0:
                self.cls_last_dim *= self.roi_feat_area
            if self.num_reg_fcs == 0:
                self.reg_last_dim *= self.roi_feat_area

        self.relu = nn.ReLU(inplace=True)
        # reconstruct fc_cls and fc_reg since input channels are changed
        if self.with_cls:
            if self.custom_cls_channels:
                cls_channels = self.loss_cls.get_cls_channels(self.num_classes)
            else:
                cls_channels = self.num_classes + 1
            cls_predictor_cfg_ = self.cls_predictor_cfg.copy()
            in_dim = self.cls_last_dim
            if self.use_mediator:
                in_dim = self.cls_last_dim + self.mediator_dim

            cls_predictor_cfg_.update(
                in_features=in_dim, out_features=cls_channels)
            self.fc_cls = MODELS.build(cls_predictor_cfg_)
        if self.with_reg:
            box_dim = self.bbox_coder.encode_size
            out_dim_reg = box_dim if self.reg_class_agnostic else \
                box_dim * self.num_classes
            reg_predictor_cfg_ = self.reg_predictor_cfg.copy()
            if isinstance(reg_predictor_cfg_, (dict, ConfigDict)):
                in_dim_reg = self.reg_last_dim
                if self.use_mediator:
                    in_dim_reg = self.reg_last_dim + self.mediator_dim

                reg_predictor_cfg_.update(
                    in_features=in_dim_reg, out_features=out_dim_reg)
            self.fc_reg = MODELS.build(reg_predictor_cfg_)

        if init_cfg is None:
            # when init_cfg is None,
            # It has been set to
            # [[dict(type='Normal', std=0.01, override=dict(name='fc_cls'))],
            #  [dict(type='Normal', std=0.001, override=dict(name='fc_reg'))]
            # after `super(ConvFCBBoxHead, self).__init__()`
            # we only need to append additional configuration
            # for `shared_fcs`, `cls_fcs` and `reg_fcs`
            self.init_cfg += [
                dict(
                    type='Xavier',
                    distribution='uniform',
                    override=[
                        dict(name='shared_fcs'),
                        dict(name='cls_fcs'),
                        dict(name='reg_fcs')
                    ])
            ]

    def _add_conv_fc_branch(self,
                            num_branch_convs: int,
                            num_branch_fcs: int,
                            in_channels: int,
                            is_shared: bool = False) -> tuple:
        """Add shared or separable branch.

        convs -> avg pool (optional) -> fcs
        """
        last_layer_dim = in_channels
        # add branch specific conv layers
        branch_convs = nn.ModuleList()
        if num_branch_convs > 0:
            for i in range(num_branch_convs):
                conv_in_channels = (
                    last_layer_dim if i == 0 else self.conv_out_channels)
                branch_convs.append(
                    ConvModule(
                        conv_in_channels,
                        self.conv_out_channels,
                        3,
                        padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg))
            last_layer_dim = self.conv_out_channels
        # add branch specific fc layers
        branch_fcs = nn.ModuleList()
        if num_branch_fcs > 0:
            # for shared branch, only consider self.with_avg_pool
            # for separated branches, also consider self.num_shared_fcs
            if (is_shared
                    or self.num_shared_fcs == 0) and not self.with_avg_pool:
                last_layer_dim *= self.roi_feat_area
            for i in range(num_branch_fcs):
                fc_in_channels = (
                    last_layer_dim if i == 0 else self.fc_out_channels)
                branch_fcs.append(
                    nn.Linear(fc_in_channels, self.fc_out_channels))
            last_layer_dim = self.fc_out_channels
        return branch_convs, branch_fcs, last_layer_dim

    def compute_mediator(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [N, D] RoI FC feature
        return: m [N, d]
        """
        z = self.confounder_dict.to(x.device)  # [C, D]

        q = self.fc_x(x)  # [N, d]
        k = self.fc_z(z)  # [C, d]
        v = self.fc_zv(z)  # [C, d]

        q = F.normalize(q, dim=1)
        k = F.normalize(k, dim=1)
        v = F.normalize(v, dim=1)

        attn = torch.matmul(q, k.t()) / (q.shape[1] ** 0.5)  # [N, C]
        attn = F.softmax(attn, dim=1)

        m = torch.matmul(attn, v)  # [N, d]
        return m

    def forward(self, x: Tuple[Tensor]) -> tuple:
        """Forward features from the upstream network.

        Args:
            x (tuple[Tensor]): Features from the upstream network, each is
                a 4D-tensor.

        Returns:
            tuple: A tuple of classification scores and bbox prediction.

                - cls_score (Tensor): Classification scores for all \
                    scale levels, each is a 4D-tensor, the channels number \
                    is num_base_priors * num_classes.
                - bbox_pred (Tensor): Box energies / deltas for all \
                    scale levels, each is a 4D-tensor, the channels number \
                    is num_base_priors * 4.
        """
        # shared part
        if self.num_shared_convs > 0:
            for conv in self.shared_convs:
                x = conv(x)

        if self.num_shared_fcs > 0:
            if self.with_avg_pool:
                x = self.avg_pool(x)

            x = x.flatten(1)

            for fc in self.shared_fcs:
                x = self.relu(fc(x))

            if self.use_mediator:
                m = self.compute_mediator(x)
                x = torch.cat([x, m], dim=1)

        # separate branches
        x_cls = x
        x_reg = x

        for conv in self.cls_convs:
            x_cls = conv(x_cls)
        if x_cls.dim() > 2:
            if self.with_avg_pool:
                x_cls = self.avg_pool(x_cls)
            x_cls = x_cls.flatten(1)
        for fc in self.cls_fcs:
            x_cls = self.relu(fc(x_cls))

        for conv in self.reg_convs:
            x_reg = conv(x_reg)
        if x_reg.dim() > 2:
            if self.with_avg_pool:
                x_reg = self.avg_pool(x_reg)
            x_reg = x_reg.flatten(1)
        for fc in self.reg_fcs:
            x_reg = self.relu(fc(x_reg))

        cls_score = self.fc_cls(x_cls) if self.with_cls else None
        bbox_pred = self.fc_reg(x_reg) if self.with_reg else None
        return cls_score, bbox_pred

@MODELS.register_module()
class Shared2FCBBoxHead_ICTAIIntervention(BBoxHead):
    def __init__(self,
                 num_shared_convs: int = 0,
                 num_shared_fcs: int = 2,
                 num_cls_convs: int = 0,
                 num_cls_fcs: int = 0,
                 num_reg_convs: int = 0,
                 num_reg_fcs: int = 0,
                 conv_out_channels: int = 256,
                 fc_out_channels: int = 1024,
                 conv_cfg: Optional[Union[dict, ConfigDict]] = None,
                 norm_cfg: Optional[Union[dict, ConfigDict]] = None,
                 init_cfg: Optional[Union[dict, ConfigDict]] = None,
                 use_mediator=True,
                 confounder_path=None,
                 mediator_dim=1024,
                 *args,
                 **kwargs) -> None:
        super().__init__(*args, init_cfg=init_cfg, **kwargs)
        assert (num_shared_convs + num_shared_fcs + num_cls_convs +
                num_cls_fcs + num_reg_convs + num_reg_fcs > 0)
        if num_cls_convs > 0 or num_reg_convs > 0:
            assert num_shared_fcs == 0
        if not self.with_cls:
            assert num_cls_convs == 0 and num_cls_fcs == 0
        if not self.with_reg:
            assert num_reg_convs == 0 and num_reg_fcs == 0
        self.num_shared_convs = num_shared_convs
        self.num_shared_fcs = num_shared_fcs
        self.num_cls_convs = num_cls_convs
        self.num_cls_fcs = num_cls_fcs
        self.num_reg_convs = num_reg_convs
        self.num_reg_fcs = num_reg_fcs
        self.conv_out_channels = conv_out_channels
        self.fc_out_channels = fc_out_channels
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg

        # ================== Causal Mediator Intervention ==================
        self.use_mediator = use_mediator

        if self.use_mediator:
            assert confounder_path is not None

            conf = torch.load(confounder_path, map_location='cpu')
            num_classes = self.num_classes

            proto = _load_simple_confounder(conf, num_classes)  # [C, D]

            if isinstance(conf, dict) and 'class_counts' in conf:
                cc = conf['class_counts']
                cnt_list = [float(cc.get(c, 0)) for c in range(num_classes)]
                class_counts = torch.tensor(cnt_list, dtype=torch.float32)
                total = class_counts.sum().item()
                if total > 0:
                    exist_prior = class_counts / total
                else:
                    exist_prior = torch.full((num_classes,), 1.0 / num_classes)
            else:
                exist_prior = torch.full((num_classes,), 1.0 / num_classes)

            self.register_buffer('confounder_dict', proto)  # Z
            self.register_buffer('confounder_prior', exist_prior)  # Z

            D = proto.shape[1]
            d = mediator_dim

            # 映射矩阵 W_x, W_z
            self.fc_x = nn.Linear(D, d, bias=False)
            self.fc_z = nn.Linear(D, d, bias=False)
            self.fc_zv = nn.Linear(D, d, bias=False)

            self.mediator_dim = d

        # add shared convs and fcs
        self.shared_convs, self.shared_fcs, last_layer_dim = \
            self._add_conv_fc_branch(
                self.num_shared_convs, self.num_shared_fcs, self.in_channels,
                True)
        self.shared_out_channels = last_layer_dim

        # add cls specific branch
        self.cls_convs, self.cls_fcs, self.cls_last_dim = \
            self._add_conv_fc_branch(
                self.num_cls_convs, self.num_cls_fcs, self.shared_out_channels)

        # add reg specific branch
        self.reg_convs, self.reg_fcs, self.reg_last_dim = \
            self._add_conv_fc_branch(
                self.num_reg_convs, self.num_reg_fcs, self.shared_out_channels)

        if self.num_shared_fcs == 0 and not self.with_avg_pool:
            if self.num_cls_fcs == 0:
                self.cls_last_dim *= self.roi_feat_area
            if self.num_reg_fcs == 0:
                self.reg_last_dim *= self.roi_feat_area

        self.relu = nn.ReLU(inplace=True)
        # reconstruct fc_cls and fc_reg since input channels are changed
        if self.with_cls:
            if self.custom_cls_channels:
                cls_channels = self.loss_cls.get_cls_channels(self.num_classes)
            else:
                cls_channels = self.num_classes + 1
            cls_predictor_cfg_ = self.cls_predictor_cfg.copy()
            in_dim = self.cls_last_dim
            if self.use_mediator:
                in_dim = self.cls_last_dim + self.mediator_dim

            cls_predictor_cfg_.update(
                in_features=in_dim, out_features=cls_channels)
            self.fc_cls = MODELS.build(cls_predictor_cfg_)
        if self.with_reg:
            box_dim = self.bbox_coder.encode_size
            out_dim_reg = box_dim if self.reg_class_agnostic else \
                box_dim * self.num_classes
            reg_predictor_cfg_ = self.reg_predictor_cfg.copy()
            if isinstance(reg_predictor_cfg_, (dict, ConfigDict)):
                in_dim_reg = self.reg_last_dim
                if self.use_mediator:
                    in_dim_reg = self.reg_last_dim + self.mediator_dim

                reg_predictor_cfg_.update(
                    in_features=in_dim_reg, out_features=out_dim_reg)
            self.fc_reg = MODELS.build(reg_predictor_cfg_)

        if init_cfg is None:
            # when init_cfg is None,
            # It has been set to
            # [[dict(type='Normal', std=0.01, override=dict(name='fc_cls'))],
            #  [dict(type='Normal', std=0.001, override=dict(name='fc_reg'))]
            # after `super(ConvFCBBoxHead, self).__init__()`
            # we only need to append additional configuration
            # for `shared_fcs`, `cls_fcs` and `reg_fcs`
            self.init_cfg += [
                dict(
                    type='Xavier',
                    distribution='uniform',
                    override=[
                        dict(name='shared_fcs'),
                        dict(name='cls_fcs'),
                        dict(name='reg_fcs')
                    ])
            ]

    def _add_conv_fc_branch(self,
                            num_branch_convs: int,
                            num_branch_fcs: int,
                            in_channels: int,
                            is_shared: bool = False) -> tuple:
        """Add shared or separable branch.

        convs -> avg pool (optional) -> fcs
        """
        last_layer_dim = in_channels
        # add branch specific conv layers
        branch_convs = nn.ModuleList()
        if num_branch_convs > 0:
            for i in range(num_branch_convs):
                conv_in_channels = (
                    last_layer_dim if i == 0 else self.conv_out_channels)
                branch_convs.append(
                    ConvModule(
                        conv_in_channels,
                        self.conv_out_channels,
                        3,
                        padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg))
            last_layer_dim = self.conv_out_channels
        # add branch specific fc layers
        branch_fcs = nn.ModuleList()
        if num_branch_fcs > 0:
            # for shared branch, only consider self.with_avg_pool
            # for separated branches, also consider self.num_shared_fcs
            if (is_shared
                    or self.num_shared_fcs == 0) and not self.with_avg_pool:
                last_layer_dim *= self.roi_feat_area
            for i in range(num_branch_fcs):
                fc_in_channels = (
                    last_layer_dim if i == 0 else self.fc_out_channels)
                branch_fcs.append(
                    nn.Linear(fc_in_channels, self.fc_out_channels))
            last_layer_dim = self.fc_out_channels
        return branch_convs, branch_fcs, last_layer_dim

    def compute_mediator(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [N, D] RoI FC feature
        return: m [N, d]
        """
        z = self.confounder_dict.to(x.device)  # [C, D]
        pz = self.confounder_prior.to(x.device)     # [C]

        q = self.fc_x(x)  # [N, d]
        k = self.fc_z(z)  # [C, d]

        q = F.normalize(q, dim=1)
        k = F.normalize(k, dim=1)

        attn = torch.matmul(q, k.t()) / (q.shape[1] ** 0.5)  # [N, C]
        attn = F.softmax(attn, dim=1)

        # -------- prior-weighted intervention ----------
        weight = attn * pz.view(1, -1)  # [N, C]
        weight = weight / (weight.sum(dim=1, keepdim=True) + 1e-6)

        # 使用原始 confounder prototype
        m = torch.matmul(weight, z)  # [N, D]
        return m

    def forward(self, x: Tuple[Tensor]) -> tuple:
        """Forward features from the upstream network.

        Args:
            x (tuple[Tensor]): Features from the upstream network, each is
                a 4D-tensor.

        Returns:
            tuple: A tuple of classification scores and bbox prediction.

                - cls_score (Tensor): Classification scores for all \
                    scale levels, each is a 4D-tensor, the channels number \
                    is num_base_priors * num_classes.
                - bbox_pred (Tensor): Box energies / deltas for all \
                    scale levels, each is a 4D-tensor, the channels number \
                    is num_base_priors * 4.
        """
        # shared part
        if self.num_shared_convs > 0:
            for conv in self.shared_convs:
                x = conv(x)

        if self.num_shared_fcs > 0:
            if self.with_avg_pool:
                x = self.avg_pool(x)

            x = x.flatten(1)

            for fc in self.shared_fcs:
                x = self.relu(fc(x))

            if self.use_mediator:
                m = self.compute_mediator(x)
                x = torch.cat([x, m], dim=1)

        # separate branches
        x_cls = x
        x_reg = x

        for conv in self.cls_convs:
            x_cls = conv(x_cls)
        if x_cls.dim() > 2:
            if self.with_avg_pool:
                x_cls = self.avg_pool(x_cls)
            x_cls = x_cls.flatten(1)
        for fc in self.cls_fcs:
            x_cls = self.relu(fc(x_cls))

        for conv in self.reg_convs:
            x_reg = conv(x_reg)
        if x_reg.dim() > 2:
            if self.with_avg_pool:
                x_reg = self.avg_pool(x_reg)
            x_reg = x_reg.flatten(1)
        for fc in self.reg_fcs:
            x_reg = self.relu(fc(x_reg))

        cls_score = self.fc_cls(x_cls) if self.with_cls else None
        bbox_pred = self.fc_reg(x_reg) if self.with_reg else None
        return cls_score, bbox_pred

@MODELS.register_module()
class Shared2FCBBoxHead_ICASSPIntervention(BBoxHead):
    r"""More general bbox head, with shared conv and fc layers and two optional
    separated branches.

    .. code-block:: none

                                    /-> cls convs -> cls fcs -> cls
        shared convs -> shared fcs
                                    \-> reg convs -> reg fcs -> reg
    """  # noqa: W605

    def __init__(self,
                 num_shared_convs: int = 0,
                 num_shared_fcs: int = 2,
                 num_cls_convs: int = 0,
                 num_cls_fcs: int = 0,
                 num_reg_convs: int = 0,
                 num_reg_fcs: int = 0,
                 conv_out_channels: int = 256,
                 fc_out_channels: int = 1024,
                 conv_cfg: Optional[Union[dict, ConfigDict]] = None,
                 norm_cfg: Optional[Union[dict, ConfigDict]] = None,
                 init_cfg: Optional[Union[dict, ConfigDict]] = None,
                 use_mediator=True,
                 confounder_path=None,
                 mediator_dim=1024,
                 *args,
                 **kwargs) -> None:
        super().__init__(*args, init_cfg=init_cfg, **kwargs)
        assert (num_shared_convs + num_shared_fcs + num_cls_convs +
                num_cls_fcs + num_reg_convs + num_reg_fcs > 0)
        if num_cls_convs > 0 or num_reg_convs > 0:
            assert num_shared_fcs == 0
        if not self.with_cls:
            assert num_cls_convs == 0 and num_cls_fcs == 0
        if not self.with_reg:
            assert num_reg_convs == 0 and num_reg_fcs == 0
        self.num_shared_convs = num_shared_convs
        self.num_shared_fcs = num_shared_fcs
        self.num_cls_convs = num_cls_convs
        self.num_cls_fcs = num_cls_fcs
        self.num_reg_convs = num_reg_convs
        self.num_reg_fcs = num_reg_fcs
        self.conv_out_channels = conv_out_channels
        self.fc_out_channels = fc_out_channels
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg

        # ================== Causal Mediator Intervention ==================
        self.use_mediator = use_mediator

        if self.use_mediator:
            assert confounder_path is not None

            conf = torch.load(confounder_path, map_location='cpu')
            num_classes = self.num_classes

            proto = _load_simple_confounder(conf, num_classes)  # [C, D]

            # compute class-level prior from conf file if available, else uniform
            if isinstance(conf, dict) and 'class_counts' in conf:
                cc = conf['class_counts']
                cnt_list = [float(cc.get(c, 0)) for c in range(num_classes)]
                class_counts = torch.tensor(cnt_list, dtype=torch.float32)
                total = class_counts.sum().item()
                if total > 0:
                    exist_prior = class_counts / total
                else:
                    exist_prior = torch.full((num_classes,), 1.0 / num_classes)
            else:
                exist_prior = torch.full((num_classes,), 1.0 / num_classes)

            self.register_buffer('confounder_dict', proto)  # Z
            self.register_buffer('confounder_prior', exist_prior)  # Z

            D = proto.shape[1]
            d = mediator_dim
            self.mediator_dim = mediator_dim

            # 映射矩阵 W_x, W_z
            self.fc_x = nn.Linear(D, d, bias=False)
            self.fc_z = nn.Linear(D, d, bias=False)
            self.fc_zv = nn.Linear(D, d, bias=False)

            self.fc_mq = nn.Linear(d, d, bias=False)
            self.fc_mk = nn.Linear(d, d, bias=False)
            self.fc_mv = nn.Linear(d, d, bias=False)

            self.fc_xu = nn.Linear(self.fc_out_channels, self.fc_out_channels, bias=False)
            self.fc_mu = nn.Linear(self.mediator_dim, self.fc_out_channels, bias=False)
            self.fc_eu = nn.Linear(self.mediator_dim, self.fc_out_channels, bias=False)

            self.mediator_dim = d

        # add shared convs and fcs
        self.shared_convs, self.shared_fcs, last_layer_dim = \
            self._add_conv_fc_branch(
                self.num_shared_convs, self.num_shared_fcs, self.in_channels,
                True)
        self.shared_out_channels = last_layer_dim

        # add cls specific branch
        self.cls_convs, self.cls_fcs, self.cls_last_dim = \
            self._add_conv_fc_branch(
                self.num_cls_convs, self.num_cls_fcs, self.shared_out_channels)

        # add reg specific branch
        self.reg_convs, self.reg_fcs, self.reg_last_dim = \
            self._add_conv_fc_branch(
                self.num_reg_convs, self.num_reg_fcs, self.shared_out_channels)

        if self.num_shared_fcs == 0 and not self.with_avg_pool:
            if self.num_cls_fcs == 0:
                self.cls_last_dim *= self.roi_feat_area
            if self.num_reg_fcs == 0:
                self.reg_last_dim *= self.roi_feat_area

        self.relu = nn.ReLU(inplace=True)
        # reconstruct fc_cls and fc_reg since input channels are changed
        if self.with_cls:
            if self.custom_cls_channels:
                cls_channels = self.loss_cls.get_cls_channels(self.num_classes)
            else:
                cls_channels = self.num_classes + 1
            cls_predictor_cfg_ = self.cls_predictor_cfg.copy()
            in_dim = self.cls_last_dim
            if self.use_mediator:
                in_dim = self.mediator_dim

            cls_predictor_cfg_.update(
                in_features=in_dim, out_features=cls_channels)
            self.fc_cls = MODELS.build(cls_predictor_cfg_)
        if self.with_reg:
            box_dim = self.bbox_coder.encode_size
            out_dim_reg = box_dim if self.reg_class_agnostic else \
                box_dim * self.num_classes
            reg_predictor_cfg_ = self.reg_predictor_cfg.copy()
            if isinstance(reg_predictor_cfg_, (dict, ConfigDict)):
                in_dim_reg = self.reg_last_dim
                if self.use_mediator:
                    in_dim_reg = self.mediator_dim

                reg_predictor_cfg_.update(
                    in_features=in_dim_reg, out_features=out_dim_reg)
            self.fc_reg = MODELS.build(reg_predictor_cfg_)

        if init_cfg is None:
            # when init_cfg is None,
            # It has been set to
            # [[dict(type='Normal', std=0.01, override=dict(name='fc_cls'))],
            #  [dict(type='Normal', std=0.001, override=dict(name='fc_reg'))]
            # after `super(ConvFCBBoxHead, self).__init__()`
            # we only need to append additional configuration
            # for `shared_fcs`, `cls_fcs` and `reg_fcs`
            self.init_cfg += [
                dict(
                    type='Xavier',
                    distribution='uniform',
                    override=[
                        dict(name='shared_fcs'),
                        dict(name='cls_fcs'),
                        dict(name='reg_fcs')
                    ])
            ]

    def _add_conv_fc_branch(self,
                            num_branch_convs: int,
                            num_branch_fcs: int,
                            in_channels: int,
                            is_shared: bool = False) -> tuple:
        """Add shared or separable branch.

        convs -> avg pool (optional) -> fcs
        """
        last_layer_dim = in_channels
        # add branch specific conv layers
        branch_convs = nn.ModuleList()
        if num_branch_convs > 0:
            for i in range(num_branch_convs):
                conv_in_channels = (
                    last_layer_dim if i == 0 else self.conv_out_channels)
                branch_convs.append(
                    ConvModule(
                        conv_in_channels,
                        self.conv_out_channels,
                        3,
                        padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg))
            last_layer_dim = self.conv_out_channels
        # add branch specific fc layers
        branch_fcs = nn.ModuleList()
        if num_branch_fcs > 0:
            # for shared branch, only consider self.with_avg_pool
            # for separated branches, also consider self.num_shared_fcs
            if (is_shared
                    or self.num_shared_fcs == 0) and not self.with_avg_pool:
                last_layer_dim *= self.roi_feat_area
            for i in range(num_branch_fcs):
                fc_in_channels = (
                    last_layer_dim if i == 0 else self.fc_out_channels)
                branch_fcs.append(
                    nn.Linear(fc_in_channels, self.fc_out_channels))
            last_layer_dim = self.fc_out_channels
        return branch_convs, branch_fcs, last_layer_dim

    def compute_mediator(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [N, D] RoI FC feature
        return: m [N, d]
        """
        z = self.confounder_dict.to(x.device)  # [C, D]
        pz = self.confounder_prior.to(x.device)  # [C]

        q = self.fc_x(x)  # [N, d]
        k = self.fc_z(z)  # [C, d]
        v = self.fc_zv(z)  # [C, d]

        q = F.normalize(q, dim=1)
        k = F.normalize(k, dim=1)
        v = F.normalize(v, dim=1)

        attn = torch.matmul(q, k.t()) / (q.shape[1] ** 0.5)  # [N, C]
        attn = F.softmax(attn, dim=1)

        # -------- prior-weighted intervention ----------
        weight = attn * pz.view(1, -1)  # [N, C]
        weight = weight / (weight.sum(dim=1, keepdim=True) + 1e-6)

        m = torch.matmul(weight, v)  # [N, d]

        q_m = self.fc_mq(m)  # [N, d]
        k_m = self.fc_mk(m)  # [N, d]
        v_m = self.fc_mv(m)  # [N, d]

        q_m = F.normalize(q_m, dim=1)
        k_m = F.normalize(k_m, dim=1)
        v_m = F.normalize(v_m, dim=1)

        attn_m = torch.matmul(q_m, k_m.t()) / (q_m.shape[1] ** 0.5)
        attn_m = F.softmax(attn_m, dim=1)

        x_refined = torch.matmul(attn_m, v_m)  # [N, d]

        return m, x_refined

    def forward(self, x: Tuple[Tensor]) -> tuple:
        """Forward features from the upstream network.

        Args:
            x (tuple[Tensor]): Features from the upstream network, each is
                a 4D-tensor.

        Returns:
            tuple: A tuple of classification scores and bbox prediction.

                - cls_score (Tensor): Classification scores for all \
                    scale levels, each is a 4D-tensor, the channels number \
                    is num_base_priors * num_classes.
                - bbox_pred (Tensor): Box energies / deltas for all \
                    scale levels, each is a 4D-tensor, the channels number \
                    is num_base_priors * 4.
        """
        # shared part
        if self.num_shared_convs > 0:
            for conv in self.shared_convs:
                x = conv(x)

        if self.num_shared_fcs > 0:
            if self.with_avg_pool:
                x = self.avg_pool(x)

            x = x.flatten(1)

            for fc in self.shared_fcs:
                x = self.relu(fc(x))

            if self.use_mediator:
                m, x_refined = self.compute_mediator(x)
                x_u = (
                        self.fc_xu(x)
                        + self.fc_mu(m)
                        + self.fc_eu(x_refined)
                )

        # separate branches
        x_cls = x_u
        x_reg = x_u

        for conv in self.cls_convs:
            x_cls = conv(x_cls)
        if x_cls.dim() > 2:
            if self.with_avg_pool:
                x_cls = self.avg_pool(x_cls)
            x_cls = x_cls.flatten(1)
        for fc in self.cls_fcs:
            x_cls = self.relu(fc(x_cls))

        for conv in self.reg_convs:
            x_reg = conv(x_reg)
        if x_reg.dim() > 2:
            if self.with_avg_pool:
                x_reg = self.avg_pool(x_reg)
            x_reg = x_reg.flatten(1)
        for fc in self.reg_fcs:
            x_reg = self.relu(fc(x_reg))

        cls_score = self.fc_cls(x_cls) if self.with_cls else None
        bbox_pred = self.fc_reg(x_reg) if self.with_reg else None
        return cls_score, bbox_pred


@MODELS.register_module()
class Shared2FCBBoxHead_MyIntervention(BBoxHead):
    r"""More general bbox head, with shared conv and fc layers and two optional
    separated branches.

    .. code-block:: none

                                    /-> cls convs -> cls fcs -> cls
        shared convs -> shared fcs
                                    \-> reg convs -> reg fcs -> reg
    """  # noqa: W605

    def __init__(self,
                 num_shared_convs: int = 0,
                 num_shared_fcs: int = 2,
                 num_cls_convs: int = 0,
                 num_cls_fcs: int = 0,
                 num_reg_convs: int = 0,
                 num_reg_fcs: int = 0,
                 conv_out_channels: int = 256,
                 fc_out_channels: int = 1024,
                 conv_cfg: Optional[Union[dict, ConfigDict]] = None,
                 norm_cfg: Optional[Union[dict, ConfigDict]] = None,
                 init_cfg: Optional[Union[dict, ConfigDict]] = None,
                 use_mediator=True,
                 confounder_path=None,
                 mediator_dim=1024,
                 *args,
                 **kwargs) -> None:
        super().__init__(*args, init_cfg=init_cfg, **kwargs)
        assert (num_shared_convs + num_shared_fcs + num_cls_convs +
                num_cls_fcs + num_reg_convs + num_reg_fcs > 0)
        if num_cls_convs > 0 or num_reg_convs > 0:
            assert num_shared_fcs == 0
        if not self.with_cls:
            assert num_cls_convs == 0 and num_cls_fcs == 0
        if not self.with_reg:
            assert num_reg_convs == 0 and num_reg_fcs == 0
        self.num_shared_convs = num_shared_convs
        self.num_shared_fcs = num_shared_fcs
        self.num_cls_convs = num_cls_convs
        self.num_cls_fcs = num_cls_fcs
        self.num_reg_convs = num_reg_convs
        self.num_reg_fcs = num_reg_fcs
        self.conv_out_channels = conv_out_channels
        self.fc_out_channels = fc_out_channels
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg

        # ================== Causal Mediator Intervention ==================
        self.use_mediator = use_mediator
        # self.confounder_prior = torch.tensor([0.05289, 0.03980, 0.17547, 0.04995, 0.68190])

        if self.use_mediator:
            assert confounder_path is not None

            conf = torch.load(confounder_path, map_location='cpu')
            num_classes = self.num_classes

            # 允许 conf[c] 为 [D] 或 [K, D]
            proto_list = []
            ks = []
            for c in range(num_classes):
                if c in conf:
                    t = conf[c].float()
                    if t.ndim == 1:
                        t = t.unsqueeze(0)  # [1, D]
                    proto_list.append(t)  # will be [Kc, D]
                    ks.append(t.shape[0])
                else:
                    # later will pad; for now append a placeholder (empty) and mark k=0
                    proto_list.append(None)
                    ks.append(0)

            # 验证是否所有非空类的 D 一致
            D = None
            for t in proto_list:
                if t is None:
                    continue
                if D is None:
                    D = t.shape[1]
                else:
                    assert t.shape[1] == D, f'Prototype dim mismatch, expected {D}, got {t.shape[1]}'

            if D is None:
                raise RuntimeError('No prototypes found in confounder_path.')

            # 确定每类 proto 数 K。为简单起见，要求所有存在的类 K 相同（如果不相同可做 pad/truncate）
            K_set = set([k for k in ks if k > 0])
            if len(K_set) == 0:
                raise RuntimeError('No prototypes available in confounder file.')
            if len(K_set) > 1:
                # 如果不同则警告并以最大的 K 为准，短的类会在后面被 repeat-pad
                K = max(K_set)
            else:
                K = K_set.pop()

            # 构建 [C, K, D] tensor（对缺失或长度 < K 的类做 repeat 或 0 pad）
            proto_stack = []
            for t in proto_list:
                if t is None:
                    proto_stack.append(torch.zeros((K, D), dtype=torch.float32))
                else:
                    if t.shape[0] < K:
                        # repeat 填充
                        repeats = int(np.ceil(K / t.shape[0]))
                        t_pad = t.repeat(repeats, 1)[:K]
                    elif t.shape[0] > K:
                        t_pad = t[:K].clone()
                    else:
                        t_pad = t.clone()
                    proto_stack.append(t_pad)

            proto = torch.stack(proto_stack, dim=0)  # [C, K, D]

            # 如果你已有 class-level prior（exist_prior），保持；否则采用均匀 prior
            if hasattr(self, 'confounder_prior') and self.confounder_prior is not None:
                class_prior = self.confounder_prior  # 你原来有可能已设置
            else:
                # 均匀先验
                class_prior = torch.full((num_classes,), 1.0 / num_classes, dtype=torch.float32)

            # 将 class prior 扩展为 prototype-level prior: 每个 prototype 的 prior = class_prior[c] / K
            # proto_prior = (class_prior.view(num_classes, 1) / float(K)).view(-1)  # [C*K]
            proto_prior = None

            # 注册 buffer
            self.register_buffer('confounder_dict', proto)  # [C, K, D]
            self.register_buffer('confounder_prior_proto', proto_prior)  # [C*K]

            # 保留一些属性
            D = proto.shape[2]
            d = mediator_dim
            self.mediator_dim = mediator_dim

            # 映射矩阵 W_x, W_z
            self.fc_x = nn.Linear(D, d, bias=False)
            self.fc_z = nn.Linear(D, d, bias=False)
            self.fc_zv = nn.Linear(D, d, bias=False)

            self.fc_mq = nn.Linear(d, d, bias=False)
            self.fc_mk = nn.Linear(d, d, bias=False)
            self.fc_mv = nn.Linear(d, d, bias=False)

            self.fc_xu = nn.Linear(self.fc_out_channels, self.fc_out_channels, bias=False)
            self.fc_mu = nn.Linear(self.mediator_dim, self.fc_out_channels, bias=False)
            self.fc_eu = nn.Linear(self.mediator_dim, self.fc_out_channels, bias=False)


        # add shared convs and fcs
        self.shared_convs, self.shared_fcs, last_layer_dim = \
            self._add_conv_fc_branch(
                self.num_shared_convs, self.num_shared_fcs, self.in_channels,
                True)
        self.shared_out_channels = last_layer_dim

        # add cls specific branch
        self.cls_convs, self.cls_fcs, self.cls_last_dim = \
            self._add_conv_fc_branch(
                self.num_cls_convs, self.num_cls_fcs, self.shared_out_channels)

        # add reg specific branch
        self.reg_convs, self.reg_fcs, self.reg_last_dim = \
            self._add_conv_fc_branch(
                self.num_reg_convs, self.num_reg_fcs, self.shared_out_channels)

        if self.num_shared_fcs == 0 and not self.with_avg_pool:
            if self.num_cls_fcs == 0:
                self.cls_last_dim *= self.roi_feat_area
            if self.num_reg_fcs == 0:
                self.reg_last_dim *= self.roi_feat_area

        self.relu = nn.ReLU(inplace=True)
        # reconstruct fc_cls and fc_reg since input channels are changed
        if self.with_cls:
            if self.custom_cls_channels:
                cls_channels = self.loss_cls.get_cls_channels(self.num_classes)
            else:
                cls_channels = self.num_classes + 1
            cls_predictor_cfg_ = self.cls_predictor_cfg.copy()
            in_dim = self.cls_last_dim
            if self.use_mediator:
                in_dim = self.mediator_dim

            cls_predictor_cfg_.update(
                in_features=in_dim, out_features=cls_channels)
            self.fc_cls = MODELS.build(cls_predictor_cfg_)
        if self.with_reg:
            box_dim = self.bbox_coder.encode_size
            out_dim_reg = box_dim if self.reg_class_agnostic else \
                box_dim * self.num_classes
            reg_predictor_cfg_ = self.reg_predictor_cfg.copy()
            if isinstance(reg_predictor_cfg_, (dict, ConfigDict)):
                in_dim_reg = self.reg_last_dim
                if self.use_mediator:
                    in_dim_reg = self.mediator_dim

                reg_predictor_cfg_.update(
                    in_features=in_dim_reg, out_features=out_dim_reg)
            self.fc_reg = MODELS.build(reg_predictor_cfg_)

        if init_cfg is None:
            # when init_cfg is None,
            # It has been set to
            # [[dict(type='Normal', std=0.01, override=dict(name='fc_cls'))],
            #  [dict(type='Normal', std=0.001, override=dict(name='fc_reg'))]
            # after `super(ConvFCBBoxHead, self).__init__()`
            # we only need to append additional configuration
            # for `shared_fcs`, `cls_fcs` and `reg_fcs`
            self.init_cfg += [
                dict(
                    type='Xavier',
                    distribution='uniform',
                    override=[
                        dict(name='shared_fcs'),
                        dict(name='cls_fcs'),
                        dict(name='reg_fcs')
                    ])
            ]

    def _add_conv_fc_branch(self,
                            num_branch_convs: int,
                            num_branch_fcs: int,
                            in_channels: int,
                            is_shared: bool = False) -> tuple:
        """Add shared or separable branch.

        convs -> avg pool (optional) -> fcs
        """
        last_layer_dim = in_channels
        # add branch specific conv layers
        branch_convs = nn.ModuleList()
        if num_branch_convs > 0:
            for i in range(num_branch_convs):
                conv_in_channels = (
                    last_layer_dim if i == 0 else self.conv_out_channels)
                branch_convs.append(
                    ConvModule(
                        conv_in_channels,
                        self.conv_out_channels,
                        3,
                        padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg))
            last_layer_dim = self.conv_out_channels
        # add branch specific fc layers
        branch_fcs = nn.ModuleList()
        if num_branch_fcs > 0:
            # for shared branch, only consider self.with_avg_pool
            # for separated branches, also consider self.num_shared_fcs
            if (is_shared
                    or self.num_shared_fcs == 0) and not self.with_avg_pool:
                last_layer_dim *= self.roi_feat_area
            for i in range(num_branch_fcs):
                fc_in_channels = (
                    last_layer_dim if i == 0 else self.fc_out_channels)
                branch_fcs.append(
                    nn.Linear(fc_in_channels, self.fc_out_channels))
            last_layer_dim = self.fc_out_channels
        return branch_convs, branch_fcs, last_layer_dim

    def compute_mediator(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [N, D] RoI FC feature
        return: m [N, d], x_refined [N, d]
        该实现支持 self.confounder_dict: [C, K, D] 或 [C, D] (K=1)
        """
        # confounder_dict can be [C, K, D] or [C, D]
        z = self.confounder_dict.to(x.device)  # either [C,K,D] or [C,D]
        # flatten to prototypes: [C*K, D]
        if z.ndim == 3:
            C, K, D = z.shape
            z_flat = z.view(C * K, D)  # [C*K, D]
            proto_prior = getattr(self, 'confounder_prior_proto', None)
            if proto_prior is None:
                # fallback uniform over prototypes
                proto_prior = torch.full((C * K,), 1.0 / (C * K), device=x.device)
            else:
                proto_prior = proto_prior.to(x.device)  # [C*K]
        elif z.ndim == 2:
            # legacy single-vector per class [C, D] -> treat as K=1
            C, D = z.shape
            z_flat = z
            K = 1
            proto_prior = getattr(self, 'confounder_prior', None)
            if proto_prior is None:
                proto_prior = torch.full((C,), 1.0 / C, device=x.device)
            proto_prior = proto_prior.view(-1)  # [C]
        else:
            raise RuntimeError('confounder_dict must be 2D or 3D tensor')

        # q: [N, d]
        q = self.fc_x(x)  # [N, d]

        # k, v for prototypes: project flattened prototypes
        # NOTE: fc_z and fc_zv expect 2D inputs
        k = self.fc_z(z_flat.to(x.device))  # [C*K, d]
        v = self.fc_zv(z_flat.to(x.device))  # [C*K, d]

        # normalize for cosine-like attention
        qn = F.normalize(q, dim=1)  # [N, d]
        kn = F.normalize(k, dim=1)  # [C*K, d]
        vn = F.normalize(v, dim=1)  # [C*K, d]

        # compute raw attention: [N, C*K]
        attn_raw = torch.matmul(qn, kn.t()) / (qn.shape[1] ** 0.5)
        attn_proto = F.softmax(attn_raw, dim=1)  # across all prototypes

        # apply prototype-level prior (elementwise) then renormalize per-sample
        # proto_prior: [C*K]
        proto_prior = proto_prior.view(1, -1)  # [1, C*K]
        weight = attn_proto * proto_prior  # [N, C*K]
        weight = weight / (weight.sum(dim=1, keepdim=True) + 1e-9)  # normalize

        # aggregate to get mediator m: [N, d]
        m = torch.matmul(weight, vn)  # [N, d]

        # follow your original refinement steps (two-layer attention on m)
        q_m = self.fc_mq(m)  # [N, d]
        k_m = self.fc_mk(m)  # [N, d]
        v_m = self.fc_mv(m)  # [N, d]

        q_m = F.normalize(q_m, dim=1)
        k_m = F.normalize(k_m, dim=1)
        v_m = F.normalize(v_m, dim=1)

        attn_m = torch.matmul(q_m, k_m.t()) / (q_m.shape[1] ** 0.5)
        attn_m = F.softmax(attn_m, dim=1)

        x_refined = torch.matmul(attn_m, v_m)  # [N, d]

        return m, x_refined

    def forward(self, x: Tuple[Tensor]) -> tuple:
        """Forward features from the upstream network.

        Args:
            x (tuple[Tensor]): Features from the upstream network, each is
                a 4D-tensor.

        Returns:
            tuple: A tuple of classification scores and bbox prediction.

                - cls_score (Tensor): Classification scores for all \
                    scale levels, each is a 4D-tensor, the channels number \
                    is num_base_priors * num_classes.
                - bbox_pred (Tensor): Box energies / deltas for all \
                    scale levels, each is a 4D-tensor, the channels number \
                    is num_base_priors * 4.
        """
        # shared part
        if self.num_shared_convs > 0:
            for conv in self.shared_convs:
                x = conv(x)

        if self.num_shared_fcs > 0:
            if self.with_avg_pool:
                x = self.avg_pool(x)

            x = x.flatten(1)

            for fc in self.shared_fcs:
                x = self.relu(fc(x))

            if self.use_mediator:
                m, x_refined = self.compute_mediator(x)
                x_u = (
                        self.fc_xu(x)
                        + self.fc_mu(m)
                        + self.fc_eu(x_refined)
                )

        # separate branches
        x_cls = x_u
        x_reg = x_u

        for conv in self.cls_convs:
            x_cls = conv(x_cls)
        if x_cls.dim() > 2:
            if self.with_avg_pool:
                x_cls = self.avg_pool(x_cls)
            x_cls = x_cls.flatten(1)
        for fc in self.cls_fcs:
            x_cls = self.relu(fc(x_cls))

        for conv in self.reg_convs:
            x_reg = conv(x_reg)
        if x_reg.dim() > 2:
            if self.with_avg_pool:
                x_reg = self.avg_pool(x_reg)
            x_reg = x_reg.flatten(1)
        for fc in self.reg_fcs:
            x_reg = self.relu(fc(x_reg))

        cls_score = self.fc_cls(x_cls) if self.with_cls else None
        bbox_pred = self.fc_reg(x_reg) if self.with_reg else None
        return cls_score, bbox_pred

@MODELS.register_module()
class Shared4Conv1FCBBoxHead(ConvFCBBoxHead):

    def __init__(self, fc_out_channels: int = 1024, *args, **kwargs) -> None:
        super().__init__(
            num_shared_convs=4,
            num_shared_fcs=1,
            num_cls_convs=0,
            num_cls_fcs=0,
            num_reg_convs=0,
            num_reg_fcs=0,
            fc_out_channels=fc_out_channels,
            *args,
            **kwargs)
