
from functools import partial

import torch.nn as nn
from torchvision.models import mobilenet_v2

from src.config import CONFIG


def build_model() -> nn.Module:
    """Build MobileNetV2 adapted for CIFAR-10 images."""

    # Define the inverted residual stages as:
    # expansion factor, output channels, repeats, stride.
    residual_settings = [
        [1, 16, 1, 1],
        [6, 24, 2, 1],
        [6, 32, 3, 2],
        [6, 64, 4, 2],
        [6, 96, 3, 1],
        [6, 160, 3, 2],
        [6, 320, 1, 1]
    ]

    norm_layer = partial(
        nn.BatchNorm2d,
        eps=CONFIG.bn_eps,
        momentum=CONFIG.bn_momentum
    )

    model = mobilenet_v2(
        weights=None,
        num_classes=CONFIG.num_classes,
        width_mult=CONFIG.width_multiplier,
        dropout=CONFIG.dropout,
        inverted_residual_setting=residual_settings,
        norm_layer=norm_layer
    )

    # Preserve spatial information for 32x32 input images.
    model.features[0][0].stride = (1, 1)

    return model
