"""Aligned, clean training samples for overfit and independent gradient comparisons."""

from dataclasses import dataclass

import torch

from ..data.online import Observation, OnlinePolicy
from ..data.volumes import intensity, load_volume
from ..operators import Bands, Sampling
from ..training import tasks


@dataclass
class FixedBatch:
    base: torch.Tensor
    ref: torch.Tensor
    targets: Bands | None
    op: Sampling
    spacing: tuple[float, float]
    first_slice: int
    raw: bool
    rotated: bool


def _window(shape, op, size):
    h, w = shape
    if not size:
        return slice(None), slice(None)
    if size > min(h, w) or size % op.sx or size % op.sy:
        raise ValueError("Fixed patch_size must fit and align with the fixed scale")
    y = (h - size) // (2 * op.sy) * op.sy
    x = (w - size) // (2 * op.sx) * op.sx
    return slice(y, y + size), slice(x, x + size)


def fixed_batches(cases, op, config, samplers=(), *, sample_limit=None):
    """Freeze only selected CPU views. Lift and project before slicing the same window."""
    operators = tasks(op, config.dual_only)
    result = []
    for i, case in enumerate(cases, 1):
        if case.split != "train":
            raise ValueError("Fixed batches are restricted to training sequences")
        volume = load_volume(case, config.central)
        raw = volume.kspace is not None
        rotated = not raw and config.online.rotate90 == 1
        if rotated:
            volume, _ = OnlinePolicy(rotate90=1).prepare(
                volume, torch.device("cpu"), torch.Generator()
            )
        field = volume.images
        offset = max(0, (len(field) - sample_limit) // 2) if sample_limit else 0
        selected = slice(offset, offset + sample_limit if sample_limit else None)
        y, x = _window(field.shape[-2:], op, config.patch)
        for task in operators:
            low = volume.observe(task)
            scale = intensity(low)
            ref = field[selected] / scale
            base = task.lift(low[selected] / scale)[..., y, x].clone()
            bands = None
            if not raw and config.auxiliary:
                bands = Bands(*(v[..., y, x].clone() for v in task.bands(ref)))
            ref = ref[..., y, x].clone()
            for sampler in samplers:
                sampler.capture(
                    base,
                    ref,
                    observation=Observation(task, low, scale, None),
                    indices=torch.arange(offset, offset + len(ref)),
                    window=(y, x),
                    source=i,
                    offset=volume.metadata["slice_start"],
                    spacing=volume.spacing,
                    raw=raw,
                    geometry=("rotate90",) if rotated else (),
                    step=1,
                    scale_mode="fixed",
                    random_cutoff=False,
                )
            for start in range(0, len(ref), config.batch_size):
                sl = slice(start, start + config.batch_size)
                result.append(
                    FixedBatch(
                        base[sl],
                        ref[sl],
                        Bands(*(v[sl] for v in bands)) if bands is not None else None,
                        task,
                        volume.spacing,
                        volume.metadata["slice_start"] + offset + start,
                        raw,
                        rotated,
                    )
                )
    return result
