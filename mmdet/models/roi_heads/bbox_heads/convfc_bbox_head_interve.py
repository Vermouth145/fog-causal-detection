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

@MODELS.register_module()
class Shared2FCBBoxHead_Decouple_Interve(BBoxHead):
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

        self.prior_temperature = 1.0

        self._last_s = None
        self._last_m = None

        # ================== Causal Mediator Intervention ==================
        self.use_mediator = use_mediator
        # self.confounder_prior = torch.tensor([0.05289, 0.03980, 0.17547, 0.04995, 0.68190])

        if self.use_mediator:
            assert confounder_path is not None

            raw = torch.load(confounder_path, map_location='cpu')
            num_classes = self.num_classes

            # 支持多种格式：优先使用 raw['prototypes'] (合并格式)，否则 raw 视为 class->tensor 映射
            if isinstance(raw, dict) and 'prototypes' in raw:
                protos_dict = raw['prototypes']
                counts_dict = raw.get('proto_counts', None)
                class_counts_dict = raw.get('class_counts', None)
                proto_prior_flat = raw.get('proto_prior', None)  # optional Tensor [C * K_total]
            else:
                # fallback: treat raw as mapping class->Tensor (old format)
                protos_dict = {}
                for k, v in raw.items():
                    try:
                        cls = int(k)
                    except Exception:
                        continue
                    protos_dict[cls] = torch.tensor(v, dtype=torch.float32) if not torch.is_tensor(v) else v.float()
                counts_dict = None
                class_counts_dict = None
                proto_prior_flat = None

            # build proto list in class order 0..num_classes-1
            proto_list = []
            ks = []
            for c in range(num_classes):
                if c in protos_dict:
                    t = protos_dict[c].float()
                    if t.ndim == 1:
                        t = t.unsqueeze(0)
                    proto_list.append(t)
                    ks.append(t.shape[0])
                else:
                    proto_list.append(None)
                    ks.append(0)

            # determine per-class feature dim D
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

            # determine target K_total (use max across classes)
            K_set = set([k for k in ks if k > 0])
            if len(K_set) == 0:
                raise RuntimeError('No prototypes available in confounder file.')
            K_total = max(K_set)

            # build [C, K_total, D] by pad/truncate (repeat-padding)
            proto_stack = []
            for t in proto_list:
                if t is None:
                    proto_stack.append(torch.zeros((K_total, D), dtype=torch.float32))
                else:
                    if t.shape[0] < K_total:
                        repeats = int(np.ceil(K_total / t.shape[0]))
                        t_pad = t.repeat(repeats, 1)[:K_total]
                    elif t.shape[0] > K_total:
                        t_pad = t[:K_total].clone()
                    else:
                        t_pad = t.clone()
                    proto_stack.append(t_pad)
            proto = torch.stack(proto_stack, dim=0)  # [C, K_total, D]

            # build proto_prior: prefer proto_prior_flat if provided, else try counts/class_counts, else uniform
            if proto_prior_flat is not None:
                if not torch.is_tensor(proto_prior_flat):
                    proto_prior_flat = torch.tensor(proto_prior_flat, dtype=torch.float32)
                proto_prior_flat = proto_prior_flat.float().view(-1)
                expected_len = num_classes * K_total
                if proto_prior_flat.numel() != expected_len:
                    # try to handle case where proto_prior was saved with different per-class K (e.g. F*K)
                    # we'll re-slice/pad per-class if possible; fallback to recomputing below
                    fallback_to_counts = True
                else:
                    proto_prior = proto_prior_flat.clone()
                    fallback_to_counts = False
            else:
                fallback_to_counts = True

            if fallback_to_counts:
                # try compute from counts_dict and class_counts_dict
                if counts_dict is not None:
                    counts_stack = []
                    for c in range(num_classes):
                        if c in counts_dict:
                            cnt = torch.tensor(counts_dict[c], dtype=torch.float32).view(-1)
                            if cnt.numel() < K_total:
                                pad = torch.zeros((K_total - cnt.numel(),), dtype=cnt.dtype)
                                cnt = torch.cat([cnt, pad], dim=0)
                            else:
                                cnt = cnt[:K_total]
                        else:
                            cnt = torch.zeros((K_total,), dtype=torch.float32)
                        counts_stack.append(cnt)
                    counts_flat = torch.cat(counts_stack, dim=0)  # [C*K_total]

                    # class prior
                    if class_counts_dict is not None:
                        class_counts_tensor = torch.tensor(
                            [float(class_counts_dict.get(c, 0)) for c in range(num_classes)], dtype=torch.float32)
                        total = class_counts_tensor.sum().item()
                        if total <= 0:
                            class_prior = torch.full((num_classes,), 1.0 / num_classes, dtype=torch.float32)
                        else:
                            class_prior = class_counts_tensor / (total + 1e-12)
                        counts_per_class = counts_flat.view(num_classes, K_total)
                        inside = (counts_per_class + 1e-6) / (
                                    counts_per_class.sum(dim=1, keepdim=True) + 1e-6 * K_total)
                        proto_prior = (inside * class_prior.view(num_classes, 1)).view(-1)
                    else:
                        # normalize counts_flat
                        if counts_flat.sum() > 0:
                            proto_prior = (counts_flat + 1e-6) / (counts_flat.sum() + 1e-6 * counts_flat.numel())
                        else:
                            proto_prior = torch.full((num_classes * K_total,), 1.0 / float(num_classes * K_total),
                                                     dtype=torch.float32)
                else:
                    proto_prior = torch.full((num_classes * K_total,), 1.0 / float(num_classes * K_total),
                                             dtype=torch.float32)

            # normalize proto_prior to sum 1
            proto_prior = proto_prior.float()
            if proto_prior.sum() > 0:
                proto_prior = proto_prior / (proto_prior.sum() + 1e-12)
            else:
                proto_prior = torch.full_like(proto_prior, 1.0 / proto_prior.numel())

            # register buffers
            self.register_buffer('confounder_dict', proto)  # [C, K_total, D]
            self.register_buffer('confounder_prior_proto', proto_prior)  # [C*K_total]

            # save attributes
            self.num_protos_per_class = K_total
            D = proto.shape[2]
            d = mediator_dim
            self.mediator_dim = mediator_dim

            # define linear maps: map RoI X -> d ; map proto -> d
            # NOTE: fc_x maps from RoI fc output dim (self.fc_out_channels) to mediator dim
            self.fc_x = nn.Linear(self.fc_out_channels, d, bias=False)
            self.fc_z = nn.Linear(D, d, bias=False)
            self.fc_zv = nn.Linear(D, d, bias=False)


            # 因果特征S提取：gate self-attention
            self.fc_s = nn.Linear(self.fc_out_channels, self.mediator_dim, bias=False)
            self.fc_s_gate = nn.Linear(self.fc_out_channels, self.mediator_dim, bias=True)

            # X,M,S线性加权，用于共同预测标签Y
            self.fc_xu = nn.Linear(self.fc_out_channels, self.fc_out_channels, bias=False)
            self.fc_mu = nn.Linear(self.mediator_dim, self.fc_out_channels, bias=False)
            self.fc_su = nn.Linear(self.mediator_dim, self.fc_out_channels, bias=False)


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

    def compute_causal_feature(self, x):
        """
        x: [N, D]
        return s: [N, d]
        """
        s_raw = self.fc_s(x)
        gate = torch.sigmoid(self.fc_s_gate(x))
        s = s_raw * gate
        return s

    def orthogonal_loss(self, s, m):
        """
        s, m: [N, d]
        """
        s_norm = F.normalize(s, dim=1)
        m_norm = F.normalize(m, dim=1)
        return torch.mean(torch.sum(s_norm * m_norm, dim=1) ** 2)

    # def compute_mediator(self, x: torch.Tensor) -> torch.Tensor:
    #     """
    #     x: [N, D] RoI FC feature
    #     return: m [N, d], x_refined [N, d]
    #     该实现支持 self.confounder_dict: [C, K, D] 或 [C, D] (K=1)
    #     """
    #     # confounder_dict can be [C, K, D] or [C, D]
    #     z = self.confounder_dict.to(x.device)  # either [C,K,D] or [C,D]
    #     # flatten to prototypes: [C*K, D]
    #     if z.ndim == 3:
    #         C, K, D = z.shape
    #         z_flat = z.view(C * K, D)  # [C*K, D]
    #         proto_prior = getattr(self, 'confounder_prior_proto', None)
    #         if proto_prior is None:
    #             # fallback uniform over prototypes
    #             proto_prior = torch.full((C * K,), 1.0 / (C * K), device=x.device)
    #         else:
    #             proto_prior = proto_prior.to(x.device)  # [C*K]
    #     elif z.ndim == 2:
    #         # legacy single-vector per class [C, D] -> treat as K=1
    #         C, D = z.shape
    #         z_flat = z
    #         K = 1
    #         proto_prior = getattr(self, 'confounder_prior', None)
    #         if proto_prior is None:
    #             proto_prior = torch.full((C,), 1.0 / C, device=x.device)
    #         proto_prior = proto_prior.view(-1)  # [C]
    #     else:
    #         raise RuntimeError('confounder_dict must be 2D or 3D tensor')
    #
    #     # q: [N, d]
    #     q = self.fc_x(x)  # [N, d]
    #
    #     # k, v for prototypes: project flattened prototypes
    #     # NOTE: fc_z and fc_zv expect 2D inputs
    #     k = self.fc_z(z_flat.to(x.device))  # [C*K, d]
    #     v = self.fc_zv(z_flat.to(x.device))  # [C*K, d]
    #
    #     # normalize for cosine-like attention
    #     qn = F.normalize(q, dim=1)  # [N, d]
    #     kn = F.normalize(k, dim=1)  # [C*K, d]
    #     vn = F.normalize(v, dim=1)  # [C*K, d]
    #
    #     # compute raw attention: [N, C*K]
    #     attn_raw = torch.matmul(qn, kn.t()) / (qn.shape[1] ** 0.5)
    #     attn_proto = F.softmax(attn_raw, dim=1)  # across all prototypes
    #
    #     # apply prototype-level prior (elementwise) then renormalize per-sample
    #     # proto_prior: [C*K]
    #     proto_prior = proto_prior.view(1, -1)  # [1, C*K]
    #     weight = attn_proto * proto_prior  # [N, C*K]
    #     weight = weight / (weight.sum(dim=1, keepdim=True) + 1e-9)  # normalize
    #
    #     # aggregate to get mediator m: [N, d]
    #     m = torch.matmul(weight, vn)  # [N, d]
    #
    #     return m

    def compute_mediator(self, x: torch.Tensor, prior_temperature: float = None) -> torch.Tensor:
        """
        x: [N, D_x] RoI FC feature (D_x == self.fc_out_channels)
        return: m [N, d]
        """
        # ensure prior temp
        if prior_temperature is None:
            prior_temperature = getattr(self, 'prior_temperature', 1.0)

        z = self.confounder_dict.to(x.device)  # [C, K, D]
        if z.ndim != 3:
            # handle legacy [C, D]
            if z.ndim == 2:
                C, Dp = z.shape
                K = 1
                z_flat = z.view(C * K, Dp).to(x.device)
            else:
                raise RuntimeError('confounder_dict must be 2D or 3D tensor')
        else:
            C, K, Dp = z.shape
            z_flat = z.view(C * K, Dp).to(x.device)  # [C*K, D]

        # q: [N, d]
        q = self.fc_x(x)  # map RoI feature to mediator space

        # k, v for prototypes
        k = self.fc_z(z_flat)  # [C*K, d]
        v = self.fc_zv(z_flat)  # [C*K, d]

        # normalize for cosine-like attention
        qn = F.normalize(q, dim=1)  # [N, d]
        kn = F.normalize(k, dim=1)  # [C*K, d]
        vn = F.normalize(v, dim=1)  # [C*K, d]

        # attention logits [N, C*K]
        attn_raw = torch.matmul(qn, kn.t()) / (qn.shape[1] ** 0.5)
        attn_lik = F.softmax(attn_raw, dim=1)  # approx p(z|x)

        # prior: use buffer confounder_prior_proto if exists
        proto_prior = getattr(self, 'confounder_prior_proto', None)
        if proto_prior is None:
            proto_prior = torch.full((C * K,), 1.0 / (C * K), device=x.device)
        else:
            proto_prior = proto_prior.to(x.device).detach().float()

        # optional temperature scaling on prior (log-space)
        if prior_temperature != 1.0:
            logp = torch.log(proto_prior + 1e-12)
            proto_prior = torch.softmax(logp / prior_temperature, dim=0)

        proto_prior = proto_prior.view(1, -1)  # [1, C*K]

        # posterior-like weighting: lik * prior then renormalize per sample
        weight = attn_lik * proto_prior  # [N, C*K]
        weight = weight / (weight.sum(dim=1, keepdim=True) + 1e-12)

        # aggregate to get mediator m: [N, d]
        m = torch.matmul(weight, vn)  # [N, d]

        # save last m for possible loss usage
        self._last_m = m.detach()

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
                s = self.compute_causal_feature(x)
                m = self.compute_mediator(x, prior_temperature=getattr(self, 'prior_temperature', 1.0))
                # save for loss
                self._last_s = s.detach()
                self._last_m = m.detach()
                x_u = (
                        self.fc_xu(x)
                        + self.fc_mu(m)
                        + self.fc_su(s)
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

    def compute_orthogonal_loss(self):
        """
        Return orthogonality loss between last computed s and m.
        Use the orthogonal_loss helper defined earlier.
        """
        if not hasattr(self, '_last_s') or not hasattr(self, '_last_m'):
            # no recent forward call -> return zero
            return torch.tensor(0., device=next(self.parameters()).device)
        s = self._last_s
        m = self._last_m
        return self.orthogonal_loss(s, m)

@MODELS.register_module()
class Shared2FCBBoxHead_NoDecouple_Interve(BBoxHead):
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

        self.prior_temperature = 1.0

        self._last_s = None
        self._last_m = None

        # ================== Causal Mediator Intervention ==================
        self.use_mediator = use_mediator
        # self.confounder_prior = torch.tensor([0.05289, 0.03980, 0.17547, 0.04995, 0.68190])

        if self.use_mediator:
            assert confounder_path is not None

            raw = torch.load(confounder_path, map_location='cpu')
            num_classes = self.num_classes

            # 支持多种格式：优先使用 raw['prototypes'] (合并格式)，否则 raw 视为 class->tensor 映射
            if isinstance(raw, dict) and 'prototypes' in raw:
                protos_dict = raw['prototypes']
                counts_dict = raw.get('proto_counts', None)
                class_counts_dict = raw.get('class_counts', None)
                proto_prior_flat = raw.get('proto_prior', None)  # optional Tensor [C * K_total]
            else:
                # fallback: treat raw as mapping class->Tensor (old format)
                protos_dict = {}
                for k, v in raw.items():
                    try:
                        cls = int(k)
                    except Exception:
                        continue
                    protos_dict[cls] = torch.tensor(v, dtype=torch.float32) if not torch.is_tensor(v) else v.float()
                counts_dict = None
                class_counts_dict = None
                proto_prior_flat = None

            # build proto list in class order 0..num_classes-1
            proto_list = []
            ks = []
            for c in range(num_classes):
                if c in protos_dict:
                    t = protos_dict[c].float()
                    if t.ndim == 1:
                        t = t.unsqueeze(0)
                    proto_list.append(t)
                    ks.append(t.shape[0])
                else:
                    proto_list.append(None)
                    ks.append(0)

            # determine per-class feature dim D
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

            # determine target K_total (use max across classes)
            K_set = set([k for k in ks if k > 0])
            if len(K_set) == 0:
                raise RuntimeError('No prototypes available in confounder file.')
            K_total = max(K_set)

            # build [C, K_total, D] by pad/truncate (repeat-padding)
            proto_stack = []
            for t in proto_list:
                if t is None:
                    proto_stack.append(torch.zeros((K_total, D), dtype=torch.float32))
                else:
                    if t.shape[0] < K_total:
                        repeats = int(np.ceil(K_total / t.shape[0]))
                        t_pad = t.repeat(repeats, 1)[:K_total]
                    elif t.shape[0] > K_total:
                        t_pad = t[:K_total].clone()
                    else:
                        t_pad = t.clone()
                    proto_stack.append(t_pad)
            proto = torch.stack(proto_stack, dim=0)  # [C, K_total, D]

            # build proto_prior: prefer proto_prior_flat if provided, else try counts/class_counts, else uniform
            if proto_prior_flat is not None:
                if not torch.is_tensor(proto_prior_flat):
                    proto_prior_flat = torch.tensor(proto_prior_flat, dtype=torch.float32)
                proto_prior_flat = proto_prior_flat.float().view(-1)
                expected_len = num_classes * K_total
                if proto_prior_flat.numel() != expected_len:
                    # try to handle case where proto_prior was saved with different per-class K (e.g. F*K)
                    # we'll re-slice/pad per-class if possible; fallback to recomputing below
                    fallback_to_counts = True
                else:
                    proto_prior = proto_prior_flat.clone()
                    fallback_to_counts = False
            else:
                fallback_to_counts = True

            if fallback_to_counts:
                # try compute from counts_dict and class_counts_dict
                if counts_dict is not None:
                    counts_stack = []
                    for c in range(num_classes):
                        if c in counts_dict:
                            cnt = torch.tensor(counts_dict[c], dtype=torch.float32).view(-1)
                            if cnt.numel() < K_total:
                                pad = torch.zeros((K_total - cnt.numel(),), dtype=cnt.dtype)
                                cnt = torch.cat([cnt, pad], dim=0)
                            else:
                                cnt = cnt[:K_total]
                        else:
                            cnt = torch.zeros((K_total,), dtype=torch.float32)
                        counts_stack.append(cnt)
                    counts_flat = torch.cat(counts_stack, dim=0)  # [C*K_total]

                    # class prior
                    if class_counts_dict is not None:
                        class_counts_tensor = torch.tensor(
                            [float(class_counts_dict.get(c, 0)) for c in range(num_classes)], dtype=torch.float32)
                        total = class_counts_tensor.sum().item()
                        if total <= 0:
                            class_prior = torch.full((num_classes,), 1.0 / num_classes, dtype=torch.float32)
                        else:
                            class_prior = class_counts_tensor / (total + 1e-12)
                        counts_per_class = counts_flat.view(num_classes, K_total)
                        inside = (counts_per_class + 1e-6) / (
                                    counts_per_class.sum(dim=1, keepdim=True) + 1e-6 * K_total)
                        proto_prior = (inside * class_prior.view(num_classes, 1)).view(-1)
                    else:
                        # normalize counts_flat
                        if counts_flat.sum() > 0:
                            proto_prior = (counts_flat + 1e-6) / (counts_flat.sum() + 1e-6 * counts_flat.numel())
                        else:
                            proto_prior = torch.full((num_classes * K_total,), 1.0 / float(num_classes * K_total),
                                                     dtype=torch.float32)
                else:
                    proto_prior = torch.full((num_classes * K_total,), 1.0 / float(num_classes * K_total),
                                             dtype=torch.float32)

            # normalize proto_prior to sum 1
            proto_prior = proto_prior.float()
            if proto_prior.sum() > 0:
                proto_prior = proto_prior / (proto_prior.sum() + 1e-12)
            else:
                proto_prior = torch.full_like(proto_prior, 1.0 / proto_prior.numel())

            # register buffers
            self.register_buffer('confounder_dict', proto)  # [C, K_total, D]
            self.register_buffer('confounder_prior_proto', proto_prior)  # [C*K_total]

            # save attributes
            self.num_protos_per_class = K_total
            D = proto.shape[2]
            d = mediator_dim
            self.mediator_dim = mediator_dim

            # define linear maps: map RoI X -> d ; map proto -> d
            # NOTE: fc_x maps from RoI fc output dim (self.fc_out_channels) to mediator dim
            self.fc_x = nn.Linear(self.fc_out_channels, d, bias=False)
            self.fc_z = nn.Linear(D, d, bias=False)
            self.fc_zv = nn.Linear(D, d, bias=False)


            # 因果特征S提取：gate self-attention
            self.fc_s = nn.Linear(self.fc_out_channels, self.mediator_dim, bias=False)
            self.fc_s_gate = nn.Linear(self.fc_out_channels, self.mediator_dim, bias=True)

            # X,M,S线性加权，用于共同预测标签Y
            self.fc_xu = nn.Linear(self.fc_out_channels, self.fc_out_channels, bias=False)
            self.fc_mu = nn.Linear(self.mediator_dim, self.fc_out_channels, bias=False)
            self.fc_su = nn.Linear(self.mediator_dim, self.fc_out_channels, bias=False)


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

    def compute_causal_feature(self, x):
        """
        x: [N, D]
        return s: [N, d]
        """
        s_raw = self.fc_s(x)
        gate = torch.sigmoid(self.fc_s_gate(x))
        s = s_raw * gate
        return s

    def orthogonal_loss(self, s, m):
        """
        s, m: [N, d]
        """
        s_norm = F.normalize(s, dim=1)
        m_norm = F.normalize(m, dim=1)
        return torch.mean(torch.sum(s_norm * m_norm, dim=1) ** 2)

    # def compute_mediator(self, x: torch.Tensor) -> torch.Tensor:
    #     """
    #     x: [N, D] RoI FC feature
    #     return: m [N, d], x_refined [N, d]
    #     该实现支持 self.confounder_dict: [C, K, D] 或 [C, D] (K=1)
    #     """
    #     # confounder_dict can be [C, K, D] or [C, D]
    #     z = self.confounder_dict.to(x.device)  # either [C,K,D] or [C,D]
    #     # flatten to prototypes: [C*K, D]
    #     if z.ndim == 3:
    #         C, K, D = z.shape
    #         z_flat = z.view(C * K, D)  # [C*K, D]
    #         proto_prior = getattr(self, 'confounder_prior_proto', None)
    #         if proto_prior is None:
    #             # fallback uniform over prototypes
    #             proto_prior = torch.full((C * K,), 1.0 / (C * K), device=x.device)
    #         else:
    #             proto_prior = proto_prior.to(x.device)  # [C*K]
    #     elif z.ndim == 2:
    #         # legacy single-vector per class [C, D] -> treat as K=1
    #         C, D = z.shape
    #         z_flat = z
    #         K = 1
    #         proto_prior = getattr(self, 'confounder_prior', None)
    #         if proto_prior is None:
    #             proto_prior = torch.full((C,), 1.0 / C, device=x.device)
    #         proto_prior = proto_prior.view(-1)  # [C]
    #     else:
    #         raise RuntimeError('confounder_dict must be 2D or 3D tensor')
    #
    #     # q: [N, d]
    #     q = self.fc_x(x)  # [N, d]
    #
    #     # k, v for prototypes: project flattened prototypes
    #     # NOTE: fc_z and fc_zv expect 2D inputs
    #     k = self.fc_z(z_flat.to(x.device))  # [C*K, d]
    #     v = self.fc_zv(z_flat.to(x.device))  # [C*K, d]
    #
    #     # normalize for cosine-like attention
    #     qn = F.normalize(q, dim=1)  # [N, d]
    #     kn = F.normalize(k, dim=1)  # [C*K, d]
    #     vn = F.normalize(v, dim=1)  # [C*K, d]
    #
    #     # compute raw attention: [N, C*K]
    #     attn_raw = torch.matmul(qn, kn.t()) / (qn.shape[1] ** 0.5)
    #     attn_proto = F.softmax(attn_raw, dim=1)  # across all prototypes
    #
    #     # apply prototype-level prior (elementwise) then renormalize per-sample
    #     # proto_prior: [C*K]
    #     proto_prior = proto_prior.view(1, -1)  # [1, C*K]
    #     weight = attn_proto * proto_prior  # [N, C*K]
    #     weight = weight / (weight.sum(dim=1, keepdim=True) + 1e-9)  # normalize
    #
    #     # aggregate to get mediator m: [N, d]
    #     m = torch.matmul(weight, vn)  # [N, d]
    #
    #     return m

    def compute_mediator(self, x: torch.Tensor, prior_temperature: float = None) -> torch.Tensor:
        """
        x: [N, D_x] RoI FC feature (D_x == self.fc_out_channels)
        return: m [N, d]
        """
        # ensure prior temp
        if prior_temperature is None:
            prior_temperature = getattr(self, 'prior_temperature', 1.0)

        z = self.confounder_dict.to(x.device)  # [C, K, D]
        if z.ndim != 3:
            # handle legacy [C, D]
            if z.ndim == 2:
                C, Dp = z.shape
                K = 1
                z_flat = z.view(C * K, Dp).to(x.device)
            else:
                raise RuntimeError('confounder_dict must be 2D or 3D tensor')
        else:
            C, K, Dp = z.shape
            z_flat = z.view(C * K, Dp).to(x.device)  # [C*K, D]

        # q: [N, d]
        q = self.fc_x(x)  # map RoI feature to mediator space

        # k, v for prototypes
        k = self.fc_z(z_flat)  # [C*K, d]
        v = self.fc_zv(z_flat)  # [C*K, d]

        # normalize for cosine-like attention
        qn = F.normalize(q, dim=1)  # [N, d]
        kn = F.normalize(k, dim=1)  # [C*K, d]
        vn = F.normalize(v, dim=1)  # [C*K, d]

        # attention logits [N, C*K]
        attn_raw = torch.matmul(qn, kn.t()) / (qn.shape[1] ** 0.5)
        attn_lik = F.softmax(attn_raw, dim=1)  # approx p(z|x)

        # prior: use buffer confounder_prior_proto if exists
        proto_prior = getattr(self, 'confounder_prior_proto', None)
        if proto_prior is None:
            proto_prior = torch.full((C * K,), 1.0 / (C * K), device=x.device)
        else:
            proto_prior = proto_prior.to(x.device).detach().float()

        # optional temperature scaling on prior (log-space)
        if prior_temperature != 1.0:
            logp = torch.log(proto_prior + 1e-12)
            proto_prior = torch.softmax(logp / prior_temperature, dim=0)

        proto_prior = proto_prior.view(1, -1)  # [1, C*K]

        # posterior-like weighting: lik * prior then renormalize per sample
        weight = attn_lik * proto_prior  # [N, C*K]
        weight = weight / (weight.sum(dim=1, keepdim=True) + 1e-12)

        # aggregate to get mediator m: [N, d]
        m = torch.matmul(weight, vn)  # [N, d]

        # save last m for possible loss usage
        self._last_m = m.detach()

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
                s = self.compute_causal_feature(x)
                m = self.compute_mediator(x, prior_temperature=getattr(self, 'prior_temperature', 1.0))
                # save for loss
                self._last_s = s.detach()
                self._last_m = m.detach()
                x_u = (
                        self.fc_xu(x)
                        + self.fc_mu(m)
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

    def compute_orthogonal_loss(self):
        """
        Return orthogonality loss between last computed s and m.
        Use the orthogonal_loss helper defined earlier.
        """
        if not hasattr(self, '_last_s') or not hasattr(self, '_last_m'):
            # no recent forward call -> return zero
            return torch.tensor(0., device=next(self.parameters()).device)
        s = self._last_s
        m = self._last_m
        return self.orthogonal_loss(s, m)