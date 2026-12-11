"""Model zoo. Register new architectures with ``@MODELS.register("name")``.

A model builder receives ``num_classes``, ``in_channels``, ``norm`` and any
extra ``model.params`` from the config, and returns an ``nn.Module``.
"""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F

from .registry import MODELS


def make_norm(norm: str, channels: int) -> nn.Module:
    if norm == "bn":
        return nn.BatchNorm2d(channels)
    if norm == "gn":
        return nn.GroupNorm(min(32, channels // 2) if channels >= 4 else 1, channels)
    if norm == "none":
        return nn.Identity()
    raise ValueError(f"Unknown norm '{norm}'")


@MODELS.register("simple_cnn")
class SimpleCNN(nn.Module):
    """Small 4-layer CNN - fast baseline for 28x28 / 32x32 inputs."""

    def __init__(self, num_classes: int, in_channels: int = 3, norm: str = "gn", width: int = 64):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                                 make_norm(norm, cout), nn.ReLU(inplace=True))

        self.features = nn.Sequential(
            block(in_channels, width), block(width, width), nn.MaxPool2d(2),
            block(width, 2 * width), block(2 * width, 2 * width), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Linear(2 * width, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x))


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, cin: int, cout: int, stride: int, norm: str):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = make_norm(norm, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = make_norm(norm, cout)
        self.shortcut = nn.Identity()
        if stride != 1 or cin != cout:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False),
                                          make_norm(norm, cout))

    def forward(self, x):
        out = F.relu(self.n1(self.conv1(x)))
        out = self.n2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


#: ResNet stems (``model.params.stem``):
#: * ``cifar``    - 3x3 conv, stride 1, no max-pool: a 32x32 image stays 32x32 for the first stage
#:                  (the common choice for CIFAR / MedMNIST; the framework's default);
#: * ``imagenet`` - 7x7 conv, stride 2, then 3x3 max-pool, stride 2 (torchvision's ResNet, made for
#:                  224px images): a 32x32 image is 8x8 after the stem (28x28 -> 7x7), so the
#:                  network sees far less detail and usually reaches a lower accuracy on small images.
RESNET_STEMS = ("cifar", "imagenet")


class _CifarResNet(nn.Module):
    """ResNet built from BasicBlocks with a CIFAR-style stem (3x3, no max-pool; works for 28px
    and 32px inputs) or, with ``stem="imagenet"``, torchvision's ImageNet stem (7x7 stride 2 +
    max-pool). ``blocks`` is the number of blocks per stage."""

    blocks = (2, 2, 2, 2)
    default_stem = "cifar"

    def __init__(self, num_classes: int, in_channels: int = 3, norm: str = "gn", width: int = 64,
                 stem: str = None, zero_init_residual: bool = False):
        super().__init__()
        stem = stem or self.default_stem
        if stem == "cifar":
            self.stem = nn.Sequential(nn.Conv2d(in_channels, width, 3, 1, 1, bias=False),
                                      make_norm(norm, width), nn.ReLU(inplace=True))
        elif stem == "imagenet":
            self.stem = nn.Sequential(nn.Conv2d(in_channels, width, 7, 2, 3, bias=False),
                                      make_norm(norm, width), nn.ReLU(inplace=True),
                                      nn.MaxPool2d(3, 2, 1))
        else:
            raise ValueError(f"Unknown ResNet stem '{stem}' ({' | '.join(RESNET_STEMS)})")
        self.stem_type = stem
        layers, cin = [], width
        for n_blocks, (mult, stride) in zip(self.blocks, [(1, 1), (2, 2), (4, 2), (8, 2)]):
            cout = width * mult
            layers.append(BasicBlock(cin, cout, stride, norm))
            layers += [BasicBlock(cout, cout, 1, norm) for _ in range(n_blocks - 1)]
            cin = cout
        self.layers = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(cin, num_classes)
        # torchvision's ResNet init (as in the FedLabel reference code): Kaiming-normal convs,
        # norm weight 1 / bias 0.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Optional (model.params.zero_init_residual): zero the last norm of every residual branch
        # (Goyal et al., 2017), so each block starts as identity. Runs before 2026-12-11 had it
        # on. With few local steps it leaves 32 of ResNet-34's 36 convs without gradient at the
        # start and the backbone barely moves; FedLabel at alpha 0.1 stayed near chance.
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, BasicBlock) and getattr(m.n2, "weight", None) is not None:
                    nn.init.zeros_(m.n2.weight)

    def forward(self, x):
        x = self.pool(self.layers(self.stem(x))).flatten(1)
        return self.fc(x)


@MODELS.register("resnet18")
class ResNet18(_CifarResNet):
    """CIFAR-style ResNet-18: 2-2-2-2 blocks (FedLabel's MedMNIST model)."""

    blocks = (2, 2, 2, 2)


@MODELS.register("resnet34")
class ResNet34(_CifarResNet):
    """CIFAR-style ResNet-34: 3-4-6-3 blocks (FedLabel's CIFAR-10 model)."""

    blocks = (3, 4, 6, 3)


@MODELS.register("resnet18_imagenet")
class ResNet18ImageNet(ResNet18):
    """ResNet-18 with torchvision's ImageNet stem (7x7 stride 2 + max-pool): 32x32 -> 8x8 after
    the stem. For comparing with papers that used ``torchvision.models.resnet18`` unchanged."""

    default_stem = "imagenet"


@MODELS.register("resnet34_imagenet")
class ResNet34ImageNet(ResNet34):
    """ResNet-34 with torchvision's ImageNet stem (7x7 stride 2 + max-pool): 32x32 -> 8x8 after
    the stem. For comparing with papers that used ``torchvision.models.resnet34`` unchanged."""

    default_stem = "imagenet"


def build_model(cfg, num_classes: int, in_channels: int) -> nn.Module:
    return MODELS.build(cfg.name, num_classes=num_classes, in_channels=in_channels,
                        norm=cfg.norm, **cfg.params)
