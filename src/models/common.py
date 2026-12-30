"""Model contract and backbone shared by relay and direct predictors."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..operators import Sampling

Spacing = tuple[float, float]


@dataclass
class Prediction:
    image: Tensor
    u: Tensor | None = None
    v: Tensor | None = None
    corner: Tensor | None = None
    c1: Tensor | None = None
    c2: Tensor | None = None
    weight: Tensor | None = None


def condition(base: Tensor, op: Sampling, spacing: Spacing) -> Tensor:
    """Image, measured spacing and axis-specific sampling masks in HR coordinates."""
    if base.ndim != 4 or base.size(1) != 1:
        raise ValueError("Expected [batch, 1, height, width]")
    dx, dy = spacing
    h, w = base.shape[-2:]
    # Mark the start of each sampling cell. For B its center is op.origin.
    x = torch.arange(w, device=base.device) % op.sx == 0
    y = torch.arange(h, device=base.device)[:, None] % op.sy == 0
    return torch.cat(
        [
            base,
            torch.full_like(base, dx * op.sx),
            torch.full_like(base, dy * op.sy),
            x.to(base.dtype).expand_as(base),
            y.to(base.dtype).expand_as(base),
        ],
        dim=1,
    )


def transpose(features: Tensor) -> Tensor:
    return features[:, [0, 2, 1, 4, 3]].transpose(-2, -1)


class ResidualBlock(nn.Module):
    def __init__(self, width: int, kernel_size: int = 3, residual_scale: float = 0.1):
        super().__init__()
        self.residual_scale = residual_scale
        padding = kernel_size // 2
        self.body = nn.Sequential(
            nn.Conv2d(width, width, kernel_size, padding=padding),
            nn.ReLU(),
            nn.Conv2d(width, width, kernel_size, padding=padding),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.residual_scale * self.body(x)


class Restorer(nn.Sequential):
    def __init__(
        self,
        width: int,
        depth: int,
        inputs: int = 5,
        outputs: int = 1,
        *,
        kernel_size: int = 3,
        residual_scale: float = 0.1,
    ):
        if min(width, depth) < 1:
            raise ValueError("width and depth must be positive")
        if kernel_size < 1 or kernel_size % 2 == 0 or not 0 <= residual_scale < math.inf:
            raise ValueError(
                "Expected positive odd kernel_size and finite nonnegative residual_scale"
            )
        super().__init__(
            nn.Conv2d(inputs, width, kernel_size, padding=kernel_size // 2),
            *(ResidualBlock(width, kernel_size, residual_scale) for _ in range(depth)),
            nn.Conv2d(width, outputs, kernel_size, padding=kernel_size // 2),
        )
