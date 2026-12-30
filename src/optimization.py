"""Optimization policies shared by the training loop and the no-update preflight."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .diagnostics.health import HealthMonitor
    from .diagnostics.modules import ModuleUpdates


@dataclass(frozen=True)
class Optimization:
    optimizer: dict = field(default_factory=lambda: {"name": "Adam"})
    scheduler: dict = field(default_factory=lambda: {"name": "none"})
    precision: str = "fp32"
    gradient_clip: float | None = None
    deterministic: bool = False

    def build(self, model, lr):
        params = self.optimizer.copy()
        optimizers = {
            "Adam": torch.optim.Adam,
            "AdamW": torch.optim.AdamW,
            "SGD": torch.optim.SGD,
        }
        optimizer = optimizers[params.pop("name")](model.parameters(), lr=lr, **params)
        schedule = self.scheduler.copy()
        name = schedule.pop("name")
        schedules = {
            "StepLR": torch.optim.lr_scheduler.StepLR,
            "CosineAnnealingLR": torch.optim.lr_scheduler.CosineAnnealingLR,
            "ReduceLROnPlateau": torch.optim.lr_scheduler.ReduceLROnPlateau,
        }
        scheduler = None if name == "none" else schedules[name](optimizer, **schedule)
        return optimizer, scheduler, UpdatePolicy(next(model.parameters()).device, self)


@contextmanager
def deterministic_scope(enabled):
    """Avoid changing global algorithm policy for subsequent in-process experiments."""
    if not enabled:
        yield
        return
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    benchmark = torch.backends.cudnn.benchmark
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        yield
    finally:
        torch.backends.cudnn.benchmark = benchmark
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)


class UpdatePolicy:
    """Autocast only the forward/loss. Unscale and clip once after all tasks."""

    def __init__(self, device: torch.device, options: Optimization):
        self.device = device
        self.clip = options.gradient_clip
        self.dtype = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[
            options.precision
        ]
        self.scaler = None
        if self.dtype is not None and device.type not in ("cuda", "cpu"):
            raise ValueError("Mixed precision requires CPU or CUDA")
        if self.dtype == torch.bfloat16 and device.type == "cuda":
            with torch.cuda.device(device):
                if not torch.cuda.is_bf16_supported():
                    raise ValueError("BF16 unavailable on the requested CUDA device")
        if self.dtype == torch.float16:
            if device.type != "cuda":
                raise ValueError("FP16 training requires CUDA. Use bf16 on CPU")
            # torch.amp.GradScaler was introduced after the minimum supported torch.
            self.scaler = (
                torch.amp.GradScaler("cuda")
                if hasattr(torch.amp, "GradScaler")
                else torch.cuda.amp.GradScaler()
            )

    def autocast(self):
        if self.dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.dtype)

    def backward(self, loss):
        if self.scaler is not None:
            loss = self.scaler.scale(loss)
        loss.backward()

    def step(
        self,
        model,
        optimizer,
        health: "HealthMonitor | None" = None,
        updates: "ModuleUpdates | None" = None,
    ):
        # Inspect the accumulated, unscaled gradient once, before clipping.
        observing = health is not None or updates is not None
        if self.scaler is not None and (self.clip is not None or observing):
            self.scaler.unscale_(optimizer)
        if health is not None:
            health.before_step(model, self.scaler is not None)
        if updates is not None:
            updates.before_step(model, health.before if health is not None else {})
        norm = None
        if self.clip is not None:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.clip)
        skipped = False
        if self.scaler is None:
            optimizer.step()
        else:
            if observing:
                scale = self.scaler.get_scale()
            self.scaler.step(optimizer)
            self.scaler.update()
            if observing:
                skipped = self.scaler.get_scale() < scale
        if updates is not None:
            updates.after_step(skipped)
        if health is not None:
            health.after_step(model, optimizer, norm, self.clip, skipped)
