# Copyright (c) OpenMMLab. All rights reserved.
from .csp_darknet import CSPDarknet
from .cspnext import CSPNeXt
from .darknet import Darknet
from .detectors_resnet import DetectoRS_ResNet
from .detectors_resnext import DetectoRS_ResNeXt
from .efficientnet import EfficientNet
from .hourglass import HourglassNet
from .hrnet import HRNet
from .mobilenet_v2 import MobileNetV2
from .pvt import PyramidVisionTransformer, PyramidVisionTransformerV2
from .regnet import RegNet
from .res2net import Res2Net
from .resnest import ResNeSt
from .resnet import ResNet, ResNetV1d
from .resnext import ResNeXt
from .ssd_vgg import SSDVGG
# from .swin import SwinTransformer
from .swin_copy import SwinTransformer
# from .swin_bad import SwinTransformer
from .trident_resnet import TridentResNet
from .resnet_aodnet import ResNet_AODNet
from .resnet_fg import ResNet_FG, ResNet_FGFI, FeatureIntervention, ResNet_FGCA, ResNet_ST, ResNet_ST_MultiAlign, ResNet_FGST, ResNet_FG_Unet, UpBlock, UpNoSkip, ConvBNReLU
from .resnet_cf import ResNet_CF
from .resnet_badnet import ResNet_BADNet
from .resnet_dsnet import ResNet_DSNet

__all__ = [
    'RegNet', 'ResNet', 'ResNetV1d', 'ResNeXt', 'SSDVGG', 'HRNet',
    'MobileNetV2', 'Res2Net', 'HourglassNet', 'DetectoRS_ResNet',
    'DetectoRS_ResNeXt', 'Darknet', 'ResNeSt', 'TridentResNet', 'CSPDarknet',
    'SwinTransformer', 'PyramidVisionTransformer',
    'PyramidVisionTransformerV2', 'EfficientNet', 'CSPNeXt', 'ResNet_AODNet', 'ResNet_FG', 'ResNet_BADNet',
    'ResNet_DSNet',
    'ResNet_FGFI', 'FeatureIntervention', 'ResNet_CF', 'ResNet_FGCA', 'ResNet_ST', 'ResNet_ST_MultiAlign',
    'ResNet_FGST', 'ResNet_FG_Unet', 'UpBlock', 'UpNoSkip', 'ConvBNReLU'
]
