"""Direct, band, wavelet and non-directional controls for in-plane SR."""

import torch
from torch import Tensor, nn

from ..operators import Sampling
from .common import Prediction, Restorer, Spacing, condition, transpose


class Direct(nn.Module):
    """One-pass residual or four independent views with exactly the relay backbone."""

    def __init__(self, width: int, depth: int, *, matched: bool, **backbone):
        super().__init__()
        self.shared = Restorer(width, depth, **backbone)
        self.matched = matched

    def forward(
        self, base: Tensor, op: Sampling, spacing: Spacing = (1.0, 1.0), *, hard: bool = True
    ) -> Prediction:
        features = condition(base, op, spacing)
        if not self.matched:
            return Prediction(base + self.shared(features))
        if op.sx == 1 or op.sy == 1:
            value = (
                self.shared(transpose(features)).transpose(-2, -1)
                if op.sy > 1
                else self.shared(features)
            )
            return Prediction(base + value)

        def pair(x):
            return self.shared(x) + self.shared(x.flip(-1)).flip(-1)

        residual = (pair(features) + pair(transpose(features)).transpose(-2, -1)) / 4
        return Prediction(base + residual)


class ThreeHeads(nn.Module):
    """Independent readouts of a shared feature map, without a relay."""

    def __init__(self, width: int, depth: int, **backbone):
        super().__init__()
        self.net = Restorer(width, depth, outputs=3, **backbone)

    def forward(
        self, base: Tensor, op: Sampling, spacing: Spacing = (1.0, 1.0), *, hard: bool = True
    ) -> Prediction:
        u, v, c = self.net(condition(base, op, spacing)).chunk(3, dim=1)
        if hard:
            p = op.linear
            u, v, c = p.horizontal(u), p.vertical(v), p.corner(c)
        return Prediction(base + u + v + c, u, v, c)


class Progressive(nn.Module):
    """Four successive full residual refinements without directional separation."""

    def __init__(self, width: int, depth: int, **backbone):
        super().__init__()
        self.shared = Restorer(width, depth, **backbone)

    def forward(
        self, base: Tensor, op: Sampling, spacing: Spacing = (1.0, 1.0), *, hard: bool = True
    ) -> Prediction:
        image = base
        for _ in range(4):
            image = image + self.shared(condition(image, op, spacing)) / 4
        return Prediction(image)


class Haar(nn.Module):
    """One-level orthonormal Haar analysis and learned coefficient residuals."""

    def __init__(self, width: int, depth: int, **backbone):
        super().__init__()
        matrix = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]])
        self.register_buffer("basis", matrix.float().view(4, 1, 2, 2) / 2)
        self.net = Restorer(width, depth, inputs=8, outputs=4, **backbone)

    def forward(
        self, base: Tensor, op: Sampling, spacing: Spacing = (1.0, 1.0), *, hard: bool = True
    ) -> Prediction:
        if base.size(-2) % 2 or base.size(-1) % 2:
            raise ValueError("Haar requires even rows and columns")
        bands = torch.nn.functional.conv2d(base, self.basis, stride=2)
        info = condition(base, op, spacing)[:, 1:, ::2, ::2]
        residual = self.net(torch.cat((bands, info), dim=1))
        return Prediction(
            base + torch.nn.functional.conv_transpose2d(residual, self.basis, stride=2)
        )
