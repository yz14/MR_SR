"""Frozen inference, formal evaluation and a separate, validation-only pilot."""

import hashlib
from functools import partial
from time import perf_counter

import torch
from torch import Tensor, nn

from .data.volumes import Case, intensity, load_volume
from .metrics import score, summarize
from .models.common import Prediction, Spacing
from .operators import Sampling
from .pilot import diagnose, error_budget


def patient_key(subject: str) -> str:
    return hashlib.sha256(subject.encode()).hexdigest()[:20]


@torch.inference_mode()
def predict(
    model: nn.Module | None,
    low: Tensor,
    op: Sampling,
    spacing: Spacing,
    batch_size: int,
    *,
    hard: bool = True,
    capture=None,
    probe=None,
    lifted=None,
    policy=None,
) -> Tensor:
    """LR only. Return an HR volume on CPU, in the input intensity units."""
    if low.ndim != 4 or low.size(1) != 1 or not torch.isfinite(low).all():
        raise ValueError("Expected finite [slices,1,height,width] LR input")
    if model is not None:
        model.eval()
    if policy is not None:
        return policy.predict(
            model, low, op, spacing, batch_size, hard=hard,
            capture=capture, probe=probe, lifted=lifted,
        )
    device = next(model.parameters()).device if model is not None else low.device
    scale = intensity(low)
    images = []
    for i, batch in enumerate((low / scale).split(batch_size)):
        base = op.lift(batch.to(device))
        if lifted is not None:
            start = i * batch_size
            lifted[start : start + len(base)].copy_(base)
        if model is None:
            output = base
        else:
            prediction = model(base, op, spacing, hard=hard)
            if probe is not None:
                probe(i * batch_size, base, prediction, scale)
            output = prediction.image
            del prediction
        images.append(output.cpu())
        if capture is not None:
            capture(i * batch_size, base, images[-1], scale)
    return torch.cat(images) * scale.cpu()


@torch.inference_mode()
def evaluate(
    model: nn.Module | None,
    cases: list[Case],
    op: Sampling,
    batch_size: int,
    central: int | None = None,
    *,
    hard: bool = True,
    preview=None,
    probes=None,
    audit=None,
    policy=None,
) -> dict:
    if policy is not None and central is not None:
        raise ValueError("IP-001 inference requires full scans")
    if probes is not None and (
        model is None or not hard or op.family == "M" or any(c.split != "val" for c in cases)
    ):
        raise ValueError("Model probes require standard validation with a model")
    rows = []
    for index, case in enumerate(cases, 1):
        start = perf_counter()
        volume = load_volume(case, central)
        if policy is not None and volume.kspace is None:
            raise ValueError("IP-001 inference requires real k-space evaluation data")
        if audit is not None and audit.skip(index, case, volume, op):
            continue
        low = volume.observe(op)
        lifted = (
            torch.empty_like(volume.images, device="cpu")
            if audit is not None and audit.needs_input(index)
            else None
        )
        capture = partial(preview.capture, index, volume, op) if preview is not None else None
        probe = partial(probes.capture, index, volume, op) if probes is not None else None
        output = predict(
            model,
            low,
            op,
            volume.spacing,
            batch_size,
            hard=hard,
            capture=capture,
            probe=probe,
            lifted=lifted,
            policy=policy,
        )
        elapsed = perf_counter() - start  # CPU transfer above synchronizes the device.
        scale = intensity(low)
        pred, ref = output / scale, volume.images / scale
        metric_op = Sampling("M", op.sx, op.sy) if volume.kspace is not None else op
        metrics = score(pred, ref, metric_op)
        reference_id = hashlib.sha256(volume.images.numpy()).hexdigest()
        rows.append(
            {
                "subject": patient_key(case.subject),
                "modality": case.modality,
                "seconds": elapsed,
                "metrics": metrics,
                "grid": volume.metadata,
                "reference_id": reference_id,
                "observation_id": hashlib.sha256(low.contiguous().numpy()).hexdigest(),
                "lr_scale": scale.item(),
            }
        )
        if audit is not None:
            audit.record(index, case, rows[-1], pred, ref, op, metric_op, lifted, scale)
        del lifted, pred, ref
    if audit is not None:
        audit.finish()
        if not rows:
            return {}
    return summarize(rows)


@torch.inference_mode()
def pilot(
    baseline: nn.Module,
    relay: nn.Module | None,
    cases: list[Case],
    op: Sampling,
    block: int,
    batch_size: int,
    central: int | None = None,
) -> dict:
    if any(case.split != "val" for case in cases):
        raise ValueError("Oracle diagnostics are restricted to validation cases")
    if op.family == "M" or min(op.sx, op.sy) == 1:
        raise ValueError("Pilot requires a linear two-axis task")
    if any(case.kspace_path is not None for case in cases):
        raise ValueError("RSS coil combination is nonlinear. Use image-only cases for the pilot")
    baseline.eval()
    if relay is not None:
        relay.eval()
    device = next(baseline.parameters()).device
    rows = []
    for case in cases:
        volume = load_volume(case, central)
        low = op.degrade(volume.images)
        scale = intensity(low)
        fields = ("image", "corner", "c1", "c2")
        outputs = {key: [] for key in fields}
        direct = []
        for batch in (low / scale).split(batch_size):
            base = op.lift(batch.to(device))
            direct.append(baseline(base, op, volume.spacing).image.cpu())
            if relay is None:
                continue
            pred = relay(base, op, volume.spacing)
            if pred.c1 is None or pred.c2 is None:
                raise ValueError("Expected a dual-order relay")
            for key in fields:
                outputs[key].append(getattr(pred, key).cpu())
        if relay is None:
            metrics = error_budget(torch.cat(direct) - volume.images / scale, op)
        else:
            joined = Prediction(**{k: torch.cat(v) for k, v in outputs.items()})
            metrics = diagnose(torch.cat(direct), joined, volume.images / scale, op, block)
        rows.append(
            {"subject": patient_key(case.subject), "modality": case.modality, "metrics": metrics}
        )
    return summarize(rows)
