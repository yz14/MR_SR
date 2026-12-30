"""In-plane sampling on the last two axes (..., rows=y, columns=x)."""

import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

import torch
from torch import Tensor


class Bands(NamedTuple):
    base: Tensor
    horizontal: Tensor
    vertical: Tensor
    corner: Tensor


@lru_cache(maxsize=128)
def frequency_limit(lr_size: int, cutoff: float) -> int:
    """Exclusive |k| bound. Decimal ratios such as 0.14 must exclude exact edge bins."""
    if cutoff == 1:
        return (lr_size + 1) // 2
    return math.ceil(lr_size * Fraction(str(cutoff)) / 2)


def _project(image: Tensor, axis: int, scale: int, block: bool, cutoff: float) -> Tensor:
    # FFTs on half precision can be unsupported (e.g. non-power-of-two MRI grids).
    if image.dtype in (torch.float16, torch.bfloat16):
        image = image.float()
    if scale == 1:
        return image
    n = image.size(axis)
    if n % scale:
        raise ValueError(f"Grid length {n} must be divisible by scale {scale}")
    if block:
        rows = image.movedim(axis, -1)
        means = rows.unflatten(-1, (-1, scale)).mean(-1)
        return means.repeat_interleave(scale, dim=-1).movedim(-1, axis)

    # Integer bin test avoids floating-point ambiguity at the coarse Nyquist.
    k = torch.arange(n, device=image.device)
    mask = torch.minimum(k, n - k) < frequency_limit(n // scale, cutoff)
    mask = mask.view(n, 1) if axis == -2 else mask
    filtered = torch.fft.ifft(torch.fft.fft(image, dim=axis) * mask, dim=axis)
    return filtered if image.is_complex() else filtered.real


@dataclass(frozen=True)
class Sampling:
    """F signed Fourier, B block means, M Fourier then magnitude.

    sx, sy are integer ratios of LR to HR spacing, always in x,y order.
    M uses an explicit F surrogate only for lifting and hard-constraint tests.
    """

    family: str = "F"
    sx: int = 2
    sy: int = 2
    phase: float = 0.0
    cutoff: float = 1.0

    def __post_init__(self):
        if self.family not in ("F", "B", "M"):
            raise ValueError("Expected family F, B or M")
        if any(type(s) is not int or s < 1 for s in (self.sx, self.sy)):
            raise ValueError("Scales must be positive integers")
        if not math.isfinite(self.phase):
            raise ValueError("Phase must be finite")
        if self.phase and self.family != "M":
            raise ValueError("Only M supports simulated phase")
        if not 0 < self.cutoff <= 1 or (self.family != "F" and self.cutoff != 1):
            raise ValueError("Only F supports a relative cutoff in (0, 1]")

    def spec(self) -> dict:
        """Keep historical checkpoint and evaluation metadata for the default operator."""
        values = asdict(self)
        if self.cutoff == 1:
            values.pop("cutoff")
        return values

    @property
    def linear(self) -> "Sampling":
        return Sampling("F", self.sx, self.sy) if self.family == "M" else self

    @property
    def origin(self) -> tuple[float, float]:
        if self.family == "B":
            return (self.sx - 1) / 2, (self.sy - 1) / 2
        return 0.0, 0.0

    def px(self, image: Tensor) -> Tensor:
        if self.family == "M":
            raise ValueError("Magnitude is nonlinear. Use .linear for the F surrogate.")
        return _project(image, -1, self.sx, self.family == "B", self.cutoff)

    def py(self, image: Tensor) -> Tensor:
        if self.family == "M":
            raise ValueError("Magnitude is nonlinear. Use .linear for the F surrogate.")
        return _project(image, -2, self.sy, self.family == "B", self.cutoff)

    def base(self, image: Tensor) -> Tensor:
        return self.py(self.px(image))

    def horizontal(self, image: Tensor) -> Tensor:
        low_y = self.py(image)
        return low_y - self.px(low_y)

    def vertical(self, image: Tensor) -> Tensor:
        low_x = self.px(image)
        return low_x - self.py(low_x)

    def corner(self, image: Tensor) -> Tensor:
        high_x = image - self.px(image)
        return high_x - self.py(high_x)

    def bands(self, image: Tensor) -> Bands:
        low_x, low_y = self.px(image), self.py(image)
        base = self.py(low_x)
        horizontal = low_y - base
        return Bands(base, horizontal, low_x - base, (image - low_x) - horizontal)

    def degrade(self, image: Tensor) -> Tensor:
        if self.family == "M" and self.phase:
            if image.is_complex():
                raise ValueError("Supply either complex data or simulated phase")
            h, w = image.shape[-2:]
            x = torch.arange(w, device=image.device, dtype=image.dtype) / w
            y = torch.arange(h, device=image.device, dtype=image.dtype)[:, None] / h
            angle = self.phase * (torch.sin(2 * torch.pi * x) + torch.cos(2 * torch.pi * y))
            image = image * torch.exp(1j * angle)
        low = self.linear.base(image)[..., :: self.sy, :: self.sx]
        return low.abs() if self.family == "M" else low

    def lift(self, low: Tensor) -> Tensor:
        if self.family == "B":
            return low.repeat_interleave(self.sy, -2).repeat_interleave(self.sx, -1)
        *dims, h, w = low.shape
        grid = low.new_zeros(*dims, h * self.sy, w * self.sx)
        grid[..., :: self.sy, :: self.sx] = low
        return self.linear.base(grid) * (self.sx * self.sy)
