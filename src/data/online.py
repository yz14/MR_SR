"""Training-only preparation of aligned images and observations, before batching."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Iterator

import torch
from torch import Tensor

from ..operators import Sampling
from .volumes import Case, Volume, intensity, load_volume


def training_volumes(
    cases: list[Case], order: list[int], central: int | None, prefetch: bool
) -> Iterator[tuple[int, Volume]]:
    """Keep sampler order. Only one future may read the next clean CPU volume."""
    if not prefetch or len(order) < 2:
        for index in order:
            yield index, load_volume(cases[index], central)
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="sr-reader") as pool:
        pending = pool.submit(load_volume, cases[order[0]], central)
        for position, index in enumerate(order):
            current = pending.result()
            if position + 1 < len(order):
                pending = pool.submit(load_volume, cases[order[position + 1]], central)
            yield index, current
            del current


@dataclass(frozen=True)
class OnlinePolicy:
    flip_x: float = 0.0
    flip_y: float = 0.0
    rotate90: float = 0.0
    device: str = "cpu"
    chunk_slices: int = 8

    def __post_init__(self):
        if any(not 0 <= p <= 1 for p in (self.flip_x, self.flip_y, self.rotate90)):
            raise ValueError("Invalid geometry probability")
        if self.device not in ("cpu", "model") or self.chunk_slices < 1:
            raise ValueError("Invalid online preprocessing settings")

    def prepare(self, volume: Volume, device: torch.device, rng: torch.Generator):
        """Draw once for the whole sequence. Never transform only the RSS of raw data."""
        if volume.kspace is not None:
            return volume, ()
        images, spacing = volume.images, volume.spacing
        if self.device == "model" and device.type == "cuda":
            images = images.to(device)
        operations = []

        def draw(probability):
            return probability > 0 and torch.rand((), generator=rng).item() < probability

        if draw(self.flip_x):
            operations.append("flip_x")
        if draw(self.flip_y):
            operations.append("flip_y")
        if draw(self.rotate90):
            operations.append("rotate90")
            spacing = spacing[::-1]

        def transform(tensor):
            if tensor is None:
                return None
            for operation in operations:
                if operation == "rotate90":
                    tensor = torch.rot90(tensor, 1, (-2, -1))
                else:
                    tensor = tensor.flip(-1 if operation == "flip_x" else -2)
            return tensor

        # The original metadata describes the source grid. Only the training view changes.
        return replace(
            volume,
            images=transform(images),
            segmentation=transform(volume.segmentation),
            spacing=spacing,
        ), tuple(operations)


def add_noise(
    low: Tensor,
    noise_max: float,
    rng: torch.Generator,
    *,
    noise_min: float = 0.0,
    probability: float = 1.0,
):
    """Return the noisy LR and the actual per-slice relative and absolute sigma."""
    if not noise_max or probability == 0:
        return low, None
    # CPU keeps the historical draw order. CUDA uses the saved device RNG stream.
    generator = rng if low.device.type == "cpu" else None
    peak = low.abs().amax(dim=(-2, -1), keepdim=True)
    level = torch.rand(peak.shape, generator=generator, device=low.device) * (noise_max - noise_min)
    if noise_min:
        level += noise_min
    if probability < 1:
        level *= torch.rand(peak.shape, generator=generator, device=low.device) < probability
    sigma = level * peak
    samples = torch.randn(low.shape, dtype=low.dtype, generator=generator, device=low.device)
    return low + sigma * samples, (level.flatten(), sigma.flatten())


@dataclass(frozen=True)
class Observation:
    op: Sampling
    low: Tensor
    scale: Tensor
    noise: tuple[Tensor, Tensor] | None


def observe(
    volume: Volume,
    op: Sampling,
    rng: torch.Generator,
    chunk_slices: int,
    noise_max: float,
    noise_min: float,
    probability: float,
) -> Observation:
    """Chunk temporary CUDA tensors along S only. Always normalize over the whole case."""
    images = volume.images

    def noisy(low):
        return add_noise(
            low.contiguous(), noise_max, rng, noise_min=noise_min, probability=probability
        )

    if images.device.type != "cuda" or len(images) <= chunk_slices:
        low, noise = noisy(volume.observe(op))
    else:
        count, channels, height, width = images.shape
        low = images.new_empty((count, channels, height // op.sy, width // op.sx))
        noise = None
        for start in range(0, count, chunk_slices):
            section = slice(start, start + chunk_slices)
            part, levels = noisy(op.degrade(images[section]))
            low[section] = part
            if levels is not None:
                if noise is None:
                    noise = (images.new_empty((count,)), images.new_empty((count,)))
                noise[0][section], noise[1][section] = levels
    return Observation(op, low, intensity(low), noise)
