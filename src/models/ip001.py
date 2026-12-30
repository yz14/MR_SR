"""IP-001. Only predictions can enter the second leg of a relay."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..operators import Sampling
from .common import Prediction, Restorer, Spacing, condition, transpose


class Gate(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(4, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, 1, 1)
        )
        # Enabling the head from a trained mean model preserves its predictions.
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, context: Tensor, c1: Tensor, c2: Tensor) -> Tensor:
        dx = F.pad(context.diff(dim=-1), (0, 1, 0, 0))
        dy = F.pad(context.diff(dim=-2), (0, 0, 0, 1))
        features = torch.cat((c1 - c2, (c1 - c2).abs(), dx.abs(), dy.abs()), dim=1)
        return self.layers(features).sigmoid()


class Relay(nn.Module):
    def __init__(self, width: int, depth: int, fusion: str = "mean", **backbone):
        super().__init__()
        if fusion not in ("mean", "adaptive", "xy", "yx"):
            raise ValueError(f"Unknown relay fusion: {fusion}")
        self.fusion = fusion
        self.shared = Restorer(width, depth, **backbone)
        self.gate = Gate(min(width, 16)) if fusion == "adaptive" else None

    def forward(
        self, base: Tensor, op: Sampling, spacing: Spacing = (1.0, 1.0), *, hard: bool = True
    ) -> Prediction:
        features = condition(base, op, spacing)
        linear = op.linear
        zero = torch.zeros_like(base)
        u = v = zero
        if op.sx > 1:
            u = self.shared(features)
            if hard:
                u = linear.horizontal(u)
        if op.sy > 1:
            v = self.shared(transpose(features)).transpose(-2, -1)
            if hard:
                v = linear.vertical(v)
        context = base + u + v
        if op.sx == 1 or op.sy == 1:
            return Prediction(context, u, v, zero)

        def project(value: Tensor) -> Tensor:
            return linear.corner(value) if hard else value

        c1 = c2 = weight = None
        if self.fusion != "yx":
            after_x = torch.cat((base + u, features[:, 1:]), dim=1)
            c1 = project(self.shared(transpose(after_x)).transpose(-2, -1))
        if self.fusion != "xy":
            after_y = torch.cat((base + v, features[:, 1:]), dim=1)
            c2 = project(self.shared(after_y))
        if c1 is None:
            corner = c2
        elif c2 is None:
            corner = c1
        else:
            weight = self.gate(context, c1, c2) if self.gate else torch.full_like(base, 0.5)
            # A spatially varying product leaks into the other three bands.
            corner = project(weight * c1 + (1 - weight) * c2)
        return Prediction(context + corner, u, v, corner, c1, c2, weight)
