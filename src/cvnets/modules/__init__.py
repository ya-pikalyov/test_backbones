#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2023 Apple Inc. All Rights Reserved.
#
# isort: skip_file
from src.cvnets.modules.base_module import BaseModule
from src.cvnets.modules.squeeze_excitation import SqueezeExcitation
from src.cvnets.modules.mobilenetv2 import InvertedResidual, InvertedResidualSE
from src.cvnets.modules.resnet_modules import (
    BasicResNetBlock,
    BottleneckResNetBlock,
)
from src.cvnets.modules.aspp_block import ASPP
from src.cvnets.modules.transformer import TransformerEncoder
from src.cvnets.modules.windowed_transformer import WindowedTransformerEncoder
from src.cvnets.modules.pspnet_module import PSP
from src.cvnets.modules.mobilevit_block import MobileViTBlock, MobileViTBlockv2
from src.cvnets.modules.feature_pyramid import FeaturePyramidNetwork
from src.cvnets.modules.ssd_heads import SSDHead, SSDInstanceHead
from src.cvnets.modules.efficientnet import EfficientNetBlock
from src.cvnets.modules.mobileone_block import MobileOneBlock, RepLKBlock
from src.cvnets.modules.swin_transformer_block import (
    SwinTransformerBlock,
    PatchMerging,
    Permute,
)
from src.cvnets.modules.regnet_modules import XRegNetBlock, AnyRegNetStage
from src.cvnets.modules.edgeformer_block import outer_frame_v1, outer_frame_v2

__all__ = [
    "InvertedResidual",
    "InvertedResidualSE",
    "BasicResNetBlock",
    "BottleneckResNetBlock",
    "ASPP",
    "TransformerEncoder",
    "WindowedTransformerEncoder",
    "SqueezeExcitation",
    "PSP",
    "MobileViTBlock",
    "MobileViTBlockv2",
    "MobileOneBlock",
    "RepLKBlock",
    "FeaturePyramidNetwork",
    "SSDHead",
    "SSDInstanceHead",
    "EfficientNetBlock",
    "SwinTransformerBlock",
    "PatchMerging",
    "Permute",
    "XRegNetBlock",
    "AnyRegNetStage",
    'outer_frame_v1',
    'outer_frame_v2',
]
