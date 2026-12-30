"""Matched training batches for all in-plane SR methods."""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data.online import OnlinePolicy, add_noise, observe, training_volumes
from .data.volumes import Case, Volume
from .input_preview import InputPreview, PairSampler
from .models.common import Prediction, Spacing
from .operators import Bands, Sampling
from .optimization import Optimization, UpdatePolicy

if TYPE_CHECKING:
    from .diagnostics.augmentation import AugmentationMonitor
    from .diagnostics.health import HealthMonitor
    from .diagnostics.modules import ActivationTrace, ModuleDiagnostics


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
    noise_min: float = 0.0
    noise_probability: float = 1.0
    random_cutoff: tuple[float, ...] = ()
    online: OnlinePolicy = OnlinePolicy()

    def __post_init__(self):
        if (
            min(self.epochs, self.batch_size) < 1
            or not 0 < self.lr < math.inf
            or not 0 <= self.auxiliary < math.inf
            or not 0 <= self.noise_min <= self.noise_max < math.inf
            or not 0 <= self.noise_probability <= 1
            or (
                self.random_cutoff
                and (
                    len(self.random_cutoff) != 2
                    or not 0 < self.random_cutoff[0] <= self.random_cutoff[1] <= 1
                )
            )
            or any(s < 2 for s in self.train_scales)
            or (self.patch is not None and self.patch < 1)
        ):
            raise ValueError("Invalid training parameters")


def training_operator(op: Sampling, config: TrainConfig, rng: torch.Generator) -> Sampling:
    """Draw per-volume geometry only in training. Validation keeps the requested grid."""
    if config.train_scales:
        index = torch.randint(len(config.train_scales), (), generator=rng).item()
        scale = config.train_scales[index]
        op = replace(op, sx=scale, sy=scale)
    elif config.swap_axes and torch.rand((), generator=rng).item() < 0.5:
        op = replace(op, sx=op.sy, sy=op.sx)
    if config.random_cutoff:
        low, high = config.random_cutoff
        op = replace(op, cutoff=low + (high - low) * torch.rand((), generator=rng).item())
    return op


def training_input(
    low: Tensor,
    noise_max: float,
    rng: torch.Generator,
    *,
    noise_min: float = 0.0,
    probability: float = 1.0,
) -> Tensor:
    """Independent Gaussian noise levels relative to each clean LR slice's peak."""
    return add_noise(low, noise_max, rng, noise_min=noise_min, probability=probability)[0]


def tasks(op: Sampling, dual_only: bool) -> tuple[Sampling, ...]:
    if op.family == "M" or min(op.sx, op.sy) == 1:
        raise ValueError("Train on a two-axis F or B task. M is a stress test.")
    if dual_only:
        return (op,)
    return (replace(op, sy=1), replace(op, sx=1), op)


def loss(
    pred: Prediction,
    ref: Tensor,
    target: Bands | None,
    auxiliary: float,
    op: Sampling,
    details: dict | None = None,
    *,
    objectives: dict | None = None,
) -> Tensor:
    primary = F.l1_loss(pred.image, ref)
    if objectives is not None:
        objectives["rec"] = primary
    if details is not None:
        details["rec"] = primary.detach()
    if target is None or not auxiliary:
        return primary
    terms = {}
    if op.sx > 1 and pred.u is not None:
        terms["u"] = F.l1_loss(pred.u, target.horizontal)
    if op.sy > 1 and pred.v is not None:
        terms["v"] = F.l1_loss(pred.v, target.vertical)
    if min(op.sx, op.sy) > 1:
        candidates = {k: c for k, c in (("c1", pred.c1), ("c2", pred.c2)) if c is not None}
        if not candidates and pred.corner is not None:
            candidates = {"corner": pred.corner}  # direct three-head control
        terms.update((k, F.l1_loss(c, target.corner)) for k, c in candidates.items())
    if not terms:
        return primary
    mean = torch.stack(list(terms.values())).mean()
    weighted = auxiliary * mean
    if objectives is not None:
        # Only the isolated diagnostic replica requests differentiable objectives.
        objectives.update(aux=weighted, **terms)
    if details is not None:
        details.update((k, x.detach()) for k, x in terms.items())
        details["aux"] = mean.detach()
    return primary + weighted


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
    capture: Callable[[Tensor, Tensor], None] | None = None,
    health: "HealthMonitor | None" = None,
    activations: "ActivationTrace | None" = None,
) -> Tensor:
    # Degradation, scaling, lifting and reference bands all use the entire FOV.
    y, x = window
    base = op.lift(low)[..., y, x]
    reference = ref[..., y, x]
    if capture is not None:
        capture(base, reference)
    prediction = (
        activations.forward(model, base, op, spacing) if activations else model(base, op, spacing)
    )
    target = None
    if auxiliary and prediction.u is not None:
        target = Bands(*(band[..., y, x] for band in op.bands(ref)))
    if health is None:
        return loss(prediction, reference, target, auxiliary, op)
    details = {} if health.options.loss_breakdown else None
    result = loss(prediction, reference, target, auxiliary, op, details)
    health.observe(op, base, prediction.image, reference, result, details)
    return result


def _capture(samplers, base, reference, **metadata):
    for sampler in samplers:
        sampler.capture(base, reference, **metadata)


def train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    cases: list[Case],
    op: Sampling,
    config: TrainConfig,
    rng: torch.Generator,
    update: UpdatePolicy | None = None,
    prefetch: bool = False,
    preview: InputPreview | None = None,
    health: "HealthMonitor | None" = None,
    samples: PairSampler | None = None,
    augmentation: "AugmentationMonitor | None" = None,
    modules: "ModuleDiagnostics | None" = None,
    epoch: int = 1,
) -> dict:
    """One optimizer step includes x-only, y-only and xy for the same reference(s)."""
    device = next(model.parameters()).device
    if update is None:
        update = UpdatePolicy(device, Optimization())
    model.train()
    total, count, steps = 0.0, 0, 0
    samplers = [preview] if preview is not None else []
    if samples is not None and samples is not preview:
        samplers.append(samples)
    if augmentation is not None:
        samplers.append(augmentation)

    def train_case(i: int, original: Volume) -> None:
        # Scope all device tensors to one case, including the three LR grids.
        nonlocal total, count, steps
        volume, geometry = config.online.prepare(original, device, rng)
        images = volume.images
        selected = training_operator(op, config, rng)
        operators = tasks(selected, config.dual_only)
        observations = [
            observe(
                volume,
                task,
                rng,
                config.online.chunk_slices,
                config.noise_max,
                config.noise_min,
                config.noise_probability,
            )
            for task in operators
        ]

        if augmentation is not None:
            augmentation.begin_case(i + 1, cases[i], volume, geometry, selected, observations)
        indices = torch.randperm(len(images), generator=rng)
        for batch in indices.split(config.batch_size):
            window = crop_window(images, selected, config.patch, rng)
            optimizer.zero_grad(set_to_none=True)
            rows = batch.to(images.device)
            reference = images[rows]
            if health is not None:
                health.begin_step(steps + 1)
            activations, updates = modules.begin_step(epoch, steps + 1) if modules else (None, None)
            for obs in observations:
                capture = None
                if samplers:
                    capture = partial(
                        _capture,
                        samplers,
                        observation=obs,
                        indices=batch,
                        window=window,
                        source=i + 1,
                        offset=volume.metadata["slice_start"],
                        spacing=volume.spacing,
                        raw=volume.kspace is not None,
                        geometry=geometry,
                        step=steps + 1,
                        scale_mode=(
                            "random"
                            if config.train_scales
                            else "swapped"
                            if op.sx != selected.sx
                            else "fixed"
                        ),
                        random_cutoff=bool(config.random_cutoff),
                    )
                with update.autocast():
                    value = batch_loss(
                        model,
                        (reference / obs.scale).to(device),
                        (obs.low[rows] / obs.scale).to(device),
                        obs.op,
                        volume.spacing,
                        window,
                        # Coil combination is nonlinear. Never supervise fictitious orthogonal bands.
                        config.auxiliary if volume.kspace is None else 0.0,
                        capture,
                        health,
                        activations,
                    ) / len(operators)
                if not torch.isfinite(value):
                    raise FloatingPointError("Non-finite reconstruction loss")
                update.backward(value)
                total += value.item() * len(batch)
            if activations is not None:
                activations.finish()
            if updates is not None:
                update.step(model, optimizer, health, updates)
            elif health is None:
                update.step(model, optimizer)
            else:
                update.step(model, optimizer, health)
            if preview is not None:
                preview.publish()
            count += len(batch)
            steps += 1
        if augmentation is not None:
            augmentation.finish_case()

    order = torch.randperm(len(cases), generator=rng).tolist()
    for index, clean in training_volumes(cases, order, config.central, prefetch):
        train_case(index, clean)
        del clean
    if preview is not None:
        preview.publish(final=True)
    return {"loss": total / count, "slices": count, "steps": steps}


def initialize_adaptive(model: nn.Module, mean: nn.Module) -> None:
    """Warm-start only the shared restorer. Gate starts at an exact half."""
    if getattr(model, "fusion", None) != "adaptive" or getattr(mean, "fusion", None) != "mean":
        raise ValueError("Adaptive initialization requires a mean relay checkpoint")
    model.shared.load_state_dict(mean.shared.state_dict())
