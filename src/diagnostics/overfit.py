"""Training-only small-sample test. One step accumulates all fixed slices and tasks."""

import csv
import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from ..checkpoints import TrainingState
from ..data.online import Observation
from ..data.volumes import intensity, load_volume
from ..experiment import prepare_training, write_report
from ..input_preview import InputPreview, PairSampler
from ..operators import Bands, Sampling
from ..paths import local_path
from ..training import loss, tasks
from .gallery import write_gallery
from .health import HealthMonitor
from .predictions import isolated_inference, training_predictions
from .probes import gain, psnr


@dataclass
class FixedBatch:
    base: torch.Tensor
    ref: torch.Tensor
    targets: Bands | None
    op: Sampling
    spacing: tuple[float, float]


def _window(shape, op, size):
    h, w = shape
    if not size:
        return slice(None), slice(None)
    if size > min(h, w) or size % op.sx or size % op.sy:
        raise ValueError("overfit patch_size must fit and align with the fixed scale")
    y = (h - size) // (2 * op.sy) * op.sy
    x = (w - size) // (2 * op.sx) * op.sx
    return slice(y, y + size), slice(x, x + size)


def fixed_batches(cases, op, config, samplers=()):
    """Freeze only selected CPU views. Lift and project before slicing the same window."""
    operators = tasks(op, config.dual_only)
    result = []
    for i, case in enumerate(cases, 1):
        if case.split != "train":
            raise ValueError("Overfit is restricted to training sequences")
        volume = load_volume(case, config.central)
        raw = volume.kspace is not None
        field = volume.images
        y, x = _window(field.shape[-2:], op, config.patch)
        for task in operators:
            low = volume.observe(task)
            scale = intensity(low)
            ref = field / scale
            base = task.lift(low / scale)[..., y, x].clone()
            bands = None
            if not raw and config.auxiliary:
                bands = Bands(*(v[..., y, x].clone() for v in task.bands(ref)))
            ref = ref[..., y, x].clone()
            for sampler in samplers:
                sampler.capture(
                    base,
                    ref,
                    observation=Observation(task, low, scale, None),
                    indices=torch.arange(len(field)),
                    window=(y, x),
                    source=i,
                    offset=volume.metadata["slice_start"],
                    spacing=volume.spacing,
                    raw=raw,
                    geometry=(),
                    step=1,
                    scale_mode="fixed",
                    random_cutoff=False,
                )
            for start in range(0, len(field), config.batch_size):
                sl = slice(start, start + config.batch_size)
                result.append(
                    FixedBatch(
                        base[sl],
                        ref[sl],
                        Bands(*(v[sl] for v in bands)) if bands is not None else None,
                        task,
                        volume.spacing,
                    )
                )
    return result


def _pass(state, batches, aux, train, monitor=None, *, preflight=False):
    """Slice-weighted objective over the same finite set even with uneven microbatches."""
    device = state.update.device
    count = sum(len(b.ref) for b in batches)
    totals = dict(loss=0.0, base_mae=0.0, sr_mae=0.0, base_mse=0.0, sr_mse=0.0)
    energies = {}
    if train:
        state.model.train()
        state.optimizer.zero_grad(set_to_none=True)
    for b in batches:
        base, ref = b.base.to(device), b.ref.to(device)
        targets = Bands(*(t.to(device) for t in b.targets)) if b.targets is not None else None
        weight = len(ref) / count
        terms = {} if monitor and monitor.options.loss_breakdown else None
        with state.update.autocast() if train else torch.inference_mode():
            pred = state.model(base, b.op, b.spacing)
            value = loss(pred, ref, targets, aux, b.op, terms)
        if monitor:
            monitor.observe(b.op, base, pred.image, ref, value, terms)
        if not torch.isfinite(value):
            raise FloatingPointError("Non-finite overfit loss")
        totals["loss"] += float(value.detach()) * weight
        if train:
            if preflight:
                (value * weight).backward()  # Match unscaled gradient checks in train mode.
            else:
                state.update.backward(value * weight)
            continue
        for name, image in (("base", base), ("sr", pred.image)):
            err = (image - ref).double()
            totals[name + "_mae"] += float(err.abs().mean()) * weight
            totals[name + "_mse"] += float(err.square().mean()) * weight
        if min(b.op.sx, b.op.sy) > 1:
            for name in ("u", "v", "c1", "c2", "corner"):
                part = getattr(pred, name, None)
                if part is not None:
                    energies[name] = energies.get(name, 0.0) + float(
                        part.double().square().mean()
                    ) * len(ref)
    if not train:
        n = sum(len(b.ref) for b in batches if min(b.op.sx, b.op.sy) > 1)
        totals.update({name + "_rms": math.sqrt(v / n) for name, v in energies.items()})
        for key in ("base", "sr"):
            totals[key + "_psnr_db"] = psnr(math.sqrt(totals.pop(key + "_mse")))
        totals["mae_improvement"] = gain(totals["base_mae"], totals["sr_mae"])
    return totals


def _measure(state, batches, aux):
    with isolated_inference(state.model):
        return _pass(state, batches, aux, False)


def _record(root, step, metrics, model, pairs, options):
    row = {"step": step, **metrics}
    with (root / "metrics.csv").open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not stream.tell():
            writer.writeheader()
        writer.writerow(row)
    if pairs:
        gallery = root / "predictions"
        gallery.mkdir(exist_ok=True)
        write_gallery(
            gallery, step, 0, {"train": training_predictions(model, pairs)}, options, overfit=True
        )
    print(
        f"Overfit step={step} loss={metrics['loss']:.6g} "
        f"MAE input={metrics['base_mae']:.6g} SR={metrics['sr_mae']:.6g}",
        flush=True,
    )


def run_overfit(cfg, cases, output: Path | None, *, trace=None):
    """An isolated diagnostic with its own checkpoint signature, never a validation run."""
    opts, debug = cfg.overfit, cfg.debug
    config = cfg.train_config()
    op = cfg.degradation.sampling()
    policy = cfg.checkpoint.policy()
    init = Path(cfg.model.init_checkpoint) if cfg.model.init_checkpoint else None
    train, _, model, rng, details = prepare_training(
        cases, op, cfg.model.spec(), config, cfg.runtime.device, init, training_only=True
    )
    details["mode"] = "overfit"
    state = TrainingState.create(model, rng, details, cfg.optimization(), policy, train, [])
    if output is None:
        batches = fixed_batches(train, op, config)
        _pass(state, batches, config.auxiliary, True, preflight=True)
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients):
            raise ValueError("Missing or non-finite overfit gradients")
        print(
            f"Overfit check passed. train={len(train)}, steps={opts.steps}, fixed batches={len(batches)}"
        )
        return None

    output = local_path(output, reserve=70)
    if trace is not None:
        trace.start(len(state.history))
    root = output / "overfit"
    root.mkdir(parents=True, exist_ok=True)
    samplers = []
    if debug.input_pairs:
        samplers.append(InputPreview(output, debug.input_pairs, config.seed, 1, config.dual_only))
    preview = debug.prediction_preview
    sampler = None
    if preview.enabled:
        sampler = PairSampler(preview.train_samples, config.seed, 1, config.dual_only)
        samplers.append(sampler)
    batches = fixed_batches(train, op, config, samplers)
    if debug.input_pairs:
        samplers[0].publish(final=True)
    pairs = sampler.pairs if sampler else []
    monitor = HealthMonitor(output, debug.health) if debug.health.enabled else None
    if monitor:
        monitor.begin_epoch(1)
    initial_step = len(state.history)
    current = _measure(state, batches, config.auxiliary)
    initial = details.setdefault("initial_metrics", current)
    _record(root, initial_step, current, model, pairs, preview)
    if state.best_report and policy.save_best:
        state.export_best(root)
    train_sum = 0.0
    for step in range(initial_step + 1, opts.steps + 1):
        if monitor:
            monitor.begin_step(step)
        lr = state.optimizer.param_groups[0]["lr"]
        result = _pass(state, batches, config.auxiliary, True, monitor)
        train_sum += result["loss"]
        state.update.step(model, state.optimizer, monitor)
        measured = _measure(state, batches, config.auxiliary)
        state.history.append(dict(epoch=step, loss=result["loss"], lr=lr, measured=measured))
        if state.best_report is None or measured["loss"] < state.best_report["loss"]:
            state.record_best(step, measured)
            if policy.save_best:
                state.export_best(root)
        due = step % opts.interval_steps == 0 or step == opts.steps
        if due:
            _record(root, step, measured, model, pairs, preview)
        step_policy = replace(policy, save_last=policy.save_last and due)
        state.advance(step, root, step_policy, measured["loss"])
        if trace is not None and (
            due or (policy.save_interval and step % policy.save_interval == 0)
        ):
            trace.advance(step, root, step_policy)
    steps = opts.steps - initial_step
    slices = sum(len(b.ref) for b in batches if min(b.op.sx, b.op.sy) > 1)
    if monitor:
        monitor.finish_epoch(dict(steps=steps, slices=slices * steps, loss=train_sum / steps))
    summary = dict(
        mode="overfit",
        split="train",
        cases=len(train),
        slices=slices,
        resumed_step=initial_step,
        steps=opts.steps,
        initial=initial,
        final=measured,
        loss_reduction=gain(initial["loss"], measured["loss"]),
        improved=measured["loss"] < initial["loss"],
        beats_input=measured["sr_mae"] < measured["base_mae"],
        best_step=details["best_epoch"],
    )
    write_report(root / "summary.json", summary)
    if trace is not None:
        trace.finish()
    print("Overfit results:", root, flush=True)
    return {k: summary[k] for k in ("steps", "best_step", "loss_reduction", "beats_input")}
