"""The two small networks, both sized to run on a vessel rather than a desk.

Nothing here is large. A camera on a fishing boat runs on a single-board
computer sharing a battery with the rest of the vessel's electronics, so a
model that needs a graphics card has already failed, however well it scores.
Both networks are therefore built to train on a laptop processor in minutes and
to be shrunk further by the experiments in :mod:`catchlens.edge`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:  # torch is an optional extra; everything else in the project works without it
    import torch
    from torch import nn
    HAVE_TORCH = True
except Exception:  # pragma: no cover - exercised only where torch is absent
    HAVE_TORCH = False
    torch = None  # type: ignore
    nn = None  # type: ignore


def available() -> bool:
    """Whether the deep-learning extra is installed."""
    return HAVE_TORCH


def _block(inputs: int, outputs: int, stride: int = 1):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class CatchNet(nn.Module if HAVE_TORCH else object):
    """Finds fish and counts them, with a separate head for each job.

    Deliberately shallow. The objects it has to find are a handful of pixels
    across, so depth that shrinks the feature map past stride four destroys the
    very thing being located; the capacity goes into width at high resolution
    instead.

    Two heads, because the two questions have different answers when fish
    overlap. The heatmap says where a fish centre is, and is trained as a
    per-cell yes-or-no; at a quarter resolution two touching fish share a cell,
    so counting its peaks systematically undercounts a dense haul. The count
    head reads the whole frame at once and is trained directly against the
    number, so a crowded frame can be counted correctly even where the
    individual fish cannot be separated.

    Regressing a density map whose sum is the count was tried first and
    abandoned: with fish this small the mean-squared error is minimised by
    predicting a flat map, and the network duly did, reaching a point F1 of
    0.003 while its loss fell.
    """

    def __init__(self, width: int = 20) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            _block(3, width, stride=2),
            _block(width, width),
            _block(width, width * 2, stride=2),
            _block(width * 2, width * 2),
        )
        self.trunk = nn.Sequential(
            _block(width * 2, width * 3),
            _block(width * 3, width * 3),
            _block(width * 3, width * 2),
        )
        self.heatmap = nn.Conv2d(width * 2, 1, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.count = nn.Linear(width * 2, 1)

    def forward(self, x):
        features = self.trunk(self.stem(x))
        logits = self.heatmap(features).squeeze(1)
        pooled = self.pool(features).flatten(1)
        # Softplus keeps the count positive without the dead gradient a ReLU
        # gives once the head has been pushed below zero.
        count = nn.functional.softplus(self.count(pooled)).squeeze(1)
        return logits, count


class SpeciesNet(nn.Module if HAVE_TORCH else object):
    """Classifies which species fills the frame.

    One fish occupies about a third of a ``deck`` image, so unlike the counter
    this network can and should pool aggressively; the discriminating evidence
    is shape and colour at a coarse scale, not pixel detail.
    """

    def __init__(self, classes: int, width: int = 20) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _block(3, width, stride=2),
            _block(width, width * 2, stride=2),
            _block(width * 2, width * 2),
            _block(width * 2, width * 4, stride=2),
            _block(width * 4, width * 4),
            _block(width * 4, width * 6, stride=2),
            _block(width * 6, width * 6),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(width * 6, classes)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.head(x)


def parameters_of(model) -> int:
    """How many learned numbers a model holds."""
    return int(sum(p.numel() for p in model.parameters()))


def to_tensor(images: np.ndarray):
    """Byte images in ``(n, h, w, 3)`` to a float tensor in ``(n, 3, h, w)``."""
    array = np.ascontiguousarray(images.transpose(0, 3, 1, 2)).astype(np.float32) / 255.0
    return torch.from_numpy(array)


@dataclass
class Schedule:
    """Training settings, kept in one place so every run states them."""

    epochs: int
    batch: int
    learning_rate: float
    seed: int = 0
