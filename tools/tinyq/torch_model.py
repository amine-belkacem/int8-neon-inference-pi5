"""The FP32 PyTorch model, for the "PyTorch FP32" column of the benchmark.

SmallCNN and the preprocessing are copied from eurosat-onboard-transfer
(src/eot/models.py and src/eot/data.py, my own code, MIT) so the Pi does not
need that repository. The checkpoint is the one the ONNX models were exported
from (models/manifest.json).
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_CLASSES = 10


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, widths=(32, 64, 128, 256), dropout: float = 0.3):
        super().__init__()
        layers, c_in = [], 3
        for w in widths:
            layers.append(_block(c_in, w))
            c_in = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(c_in, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class TileClassifier(nn.Module):
    """uint8 tiles (N, 3, 64, 64) -> logits, preprocessing included, like the ONNX models."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, tiles: torch.Tensor) -> torch.Tensor:
        x = tiles.float().div(255.0)
        return self.model((x - self.mean) / self.std)


def load(path: Path) -> TileClassifier:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("model") != "small_cnn":
        raise ValueError(f"{path}: expected a small_cnn checkpoint, got {ckpt.get('model')!r}")
    model = SmallCNN()
    model.load_state_dict(ckpt["state_dict"])
    return TileClassifier(model).eval()
