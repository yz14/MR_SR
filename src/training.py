"""Matched training batches for all in-plane SR methods."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data.volumes import Case, intensity, load_volume
from .models.common import Prediction, Spacing
from .operators import Bands, Sampling


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 1
    batch_size: int = 1
    lr: float = 1e-4
    seed: int = 28
    patch: int | None = None
    auxiliary: float = 0.1
    dual_only: bool = False
    central: int | None = None
    noise_max: float = 0.0
    train_scales: tuple[int, ...] = ()
    swap_axes: bool = False

    def __post_init__(self):
        if (
            min(self.epochs, self.batch_size) < 1
            or not 0 < self.lr < math.inf
            or not 0 <= self.auxiliary < math.inf
            or not 0 <= self.noise_max < math.inf
            or any(s < 2 for s in self.train_scales)
            or (self.patch is not None and self.patch < 1)
        ):
            raise ValueError("Invalid training parameters")


def training_operator(op: Sampling, config: TrainConfig, rng: torch.Generator) -> Sampling:
    """Draw per-volume geometry only in training. Validation keeps the requested grid."""
    if config.train_scales:
        index = torch.randint(len(config.train_scales), (), generator=rng).item()
        scale = config.train_scales[index]
        return Sampling(op.family, scale, scale)
    if config.swap_axes and torch.rand((), generator=rng).item() < 0.5:
        return Sampling(op.family, op.sy, op.sx)
    return op


def training_input(low: Tensor, noise_max: float, rng: torch.Generator) -> Tensor:
    """Independent Gaussian noise levels relative to each clean LR slice's peak."""
    if not noise_max:
        return low
    peak = low.abs().amax(dim=(-2, -1), keepdim=True)
    sigma = torch.rand(peak.shape, generator=rng) * noise_max * peak
    return low + sigma * torch.randn(low.shape, dtype=low.dtype, generator=rng)


def tasks(op: Sampling, dual_only: bool) -> tuple[Sampling, ...]:
    if op.family == "M" or min(op.sx, op.sy) == 1:
        raise ValueError("Train on a two-axis F or B task. M is a stress test.")
    if dual_only:
        return (op,)
    return (Sampling(op.family, op.sx, 1), Sampling(op.family, 1, op.sy), op)


def loss(
    pred: Prediction, ref: Tensor, target: Bands | None, auxiliary: float, op: Sampling
) -> Tensor:
    primary = F.l1_loss(pred.image, ref)
    if target is None or not auxiliary:
        return primary
    terms = []
    if op.sx > 1 and pred.u is not None:
        terms.append(F.l1_loss(pred.u, target.horizontal))
    if op.sy > 1 and pred.v is not None:
        terms.append(F.l1_loss(pred.v, target.vertical))
    if min(op.sx, op.sy) > 1:
        candidates = [c for c in (pred.c1, pred.c2) if c is not None]
        if not candidates and pred.corner is not None:
            candidates = [pred.corner]  # direct three-head control
        terms.extend(F.l1_loss(c, target.corner) for c in candidates)
    return primary + auxiliary * torch.stack(terms).mean() if terms else primary


def crop_window(
    ref: Tensor, op: Sampling, patch: int | None, rng: torch.Generator
) -> tuple[slice, slice]:
    if patch is None:
        return slice(None), slice(None)
    h, w = ref.shape[-2:]
    if patch > min(h, w) or patch % op.sx or patch % op.sy:
        raise ValueError("Patch must fit and align with both sampling factors")
    y = torch.randint((h - patch) // op.sy + 1, (), generator=rng).item() * op.sy
    x = torch.randint((w - patch) // op.sx + 1, (), generator=rng).item() * op.sx
    return slice(y, y + patch), slice(x, x + patch)


def batch_loss(
    model: nn.Module,
    ref: Tensor,
    low: Tensor,
    op: Sampling,
    spacing: Spacing,
    window: tuple[slice, slice],
    auxiliary: float,
) -> Tensor:
    # Degradation, scaling, lifting and reference bands all use the entire FOV.
    y, x = window
    base = op.lift(low)[..., y, x]
    prediction = model(base, op, spacing)
    target = None
    if auxiliary and prediction.u is not None:
        target = Bands(*(band[..., y, x] for band in op.bands(ref)))
    return loss(prediction, ref[..., y, x], target, auxiliary, op)


def train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cases: list[Case],
    op: Sampling,
    config: TrainConfig,
    rng: torch.Generator,
) -> dict:
    """One optimizer step includes x-only, y-only and xy for the same reference(s)."""
    device = next(model.parameters()).device
    model.train()
    total, count, steps = 0.0, 0, 0
    for i in torch.randperm(len(cases), generator=rng).tolist():
        volume = load_volume(cases[i], config.central)
        images = volume.images
        selected = training_operator(op, config, rng)
        operators = tasks(selected, config.dual_only)
        observations = []
        for task in operators:
            low = training_input(volume.observe(task).contiguous(), config.noise_max, rng)
            observations.append((task, low, intensity(low)))

        indices = torch.randperm(len(images), generator=rng)
        for batch in indices.split(config.batch_size):
            window = crop_window(images, selected, config.patch, rng)
            optimizer.zero_grad(set_to_none=True)
            for task, low, scale in observations:
                value = batch_loss(
                    model,
                    (images[batch] / scale).to(device),
                    (low[batch] / scale).to(device),
                    task,
                    volume.spacing,
                    window,
                    # Coil combination is nonlinear. Never supervise fictitious orthogonal bands.
                    config.auxiliary if volume.kspace is None else 0.0,
                ) / len(operators)
                if not torch.isfinite(value):
                    raise FloatingPointError("Non-finite reconstruction loss")
                value.backward()
                total += value.item() * len(batch)
            optimizer.step()
            count += len(batch)
            steps += 1
    return {"loss": total / count, "slices": count, "steps": steps}


def initialize_adaptive(model: nn.Module, mean: nn.Module) -> None:
    """Warm-start only the shared restorer. Gate starts at an exact half."""
    if getattr(model, "fusion", None) != "adaptive" or getattr(mean, "fusion", None) != "mean":
        raise ValueError("Adaptive initialization requires a mean relay checkpoint")
    model.shared.load_state_dict(mean.shared.state_dict())
