"""Read-only, deterministic diagnostics for full-slice validation predictions."""

import math
from collections import defaultdict
from dataclasses import dataclass, fields
from statistics import fmean

import torch

from ..models.common import Prediction
from ..operators import Sampling
from .predictions import ValidationReservoir
from .tables import append_rows


@dataclass(frozen=True)
class Sample:
    """One normalized slice, detached on CPU. No patient identifiers or model access."""

    base: torch.Tensor
    ref: torch.Tensor
    pred: Prediction
    op: Sampling
    raw: bool


PROBES = {}


def register_probe(*names):
    """Add a model-specific mapping Sample -> scalar metrics with stable column names."""
    return register_diagnostic(PROBES, *names)


def register_diagnostic(registry, *names):
    """Bind model names to per-slice metrics for a single probe family."""

    def register(fn):
        for name in names:
            if name in registry:
                raise ValueError(f"Duplicate diagnostic for {name}")
        for name in names:
            registry[name] = fn
        return fn

    return register


def rms(image):
    return image.double().square().mean().sqrt().item()


def psnr(rmse):
    return -20 * math.log10(rmse) if rmse else math.inf


def gain(old, new):
    return 1 - new / old if old else None


def _score(image, ref, prefix):
    if image is None:
        return {prefix + "_rmse": None, prefix + "_psnr_db": None}
    error = rms(image - ref)
    return {prefix + "_rmse": error, prefix + "_psnr_db": psnr(error)}


def measure(model_name, sample):
    """Shared comparison uses the actual lifted input, never a synthetic LR."""
    sr, ref, base = sample.pred.image, sample.ref, sample.base
    row = {
        **_score(base, ref, "base"),
        **_score(sr, ref, "sr"),
        "base_rms": rms(base),
        "residual_rms": rms(sr - base),
    }
    row["rmse_improvement"] = gain(row["base_rmse"], row["sr_rmse"])
    row["psnr_gain_db"] = row["sr_psnr_db"] - row["base_psnr_db"] if row["base_rmse"] else None
    if model_name in PROBES:
        extra = PROBES[model_name](sample)
        if row.keys() & extra.keys():
            raise ValueError("Model diagnostics overwrite shared metrics")
        row.update(extra)
    return row


@register_probe("three", "ip001", "adaptive", "xy", "yx")
def components(sample):
    """Hard-projected models only. RSS has no linear reference-band interpretation."""
    p, op, ref, base = sample.pred, sample.op, sample.ref, sample.base
    result = {}
    targets = None if sample.raw else op.bands(ref)
    result["constraint_rms"] = None if sample.raw else rms(op.base(p.image - base))
    for tag, value, target in (
        ("u", p.u, "horizontal"),
        ("v", p.v, "vertical"),
        ("c1", p.c1, "corner"),
        ("c2", p.c2, "corner"),
        ("corner", p.corner, "corner"),
    ):
        truth = getattr(targets, target) if targets is not None else None
        result[tag + "_rms"] = rms(value) if value is not None else None
        if tag not in ("c1", "c2"):
            result["target_" + tag + "_rms"] = rms(truth) if truth is not None else None
        result[tag + "_rmse"] = (
            rms(value - truth) if value is not None and truth is not None else None
        )

    context = base + p.u + p.v
    result.update(_score(context, ref, "uv"))
    for key, candidate in (("xy", p.c1), ("yx", p.c2)):
        result.update(_score(context + candidate if candidate is not None else None, ref, key))
    dual = p.c1 is not None and p.c2 is not None
    result["path_difference_rms"] = rms(p.c1 - p.c2) if dual else None
    result["corner_improvement"] = gain(result["uv_rmse"], rms(p.image - ref))
    result["fusion_improvement"] = (
        gain(min(result["xy_rmse"], result["yx_rmse"]), rms(p.image - ref)) if dual else None
    )
    # Reprojection is essential for spatially varying gates. Always score actual SR above.
    equal = context + op.corner((p.c1 + p.c2) / 2) if dual else None
    result.update(_score(equal, ref, "equal"))
    result["weight_mean"] = float(p.weight.mean()) if p.weight is not None else None
    result["weight_std"] = float(p.weight.std(unbiased=False)) if p.weight is not None else None
    return result


class ValidationProbes:
    """Keep a bounded reservoir; selection is independent of batch size and epoch."""

    folder = "probes"

    def metrics(self, sample):
        return measure(self.model_name, sample)

    def __init__(self, output, model_name, seed, options):
        self.root = output / "debug" / self.folder
        self.root.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name
        self.seed = seed
        self.options = options

    def start(self, epoch, last):
        if epoch not in (1, last) and epoch % self.options.interval_epochs:
            return None
        self.epoch = epoch
        # Same fixed sample order as the validation gallery for identical quotas.
        self.reservoir = ValidationReservoir(self.options.samples, self.seed, 0)
        return self

    def capture(self, index, volume, op, start, base, pred, scale):
        for i, slot in self.reservoir.selected(len(base)):

            def copy(x):
                return (
                    x[i : i + 1].detach().to("cpu", dtype=torch.float32, copy=True)
                    if x is not None
                    else None
                )

            p = type(pred)(**{f.name: copy(getattr(pred, f.name)) for f in fields(pred)})
            unit = scale[i] if isinstance(scale, torch.Tensor) and scale.ndim else scale
            target = volume.images[start + i : start + i + 1] / unit
            sample = Sample(copy(base), target, p, op, volume.kspace is not None)
            item = (index, volume.metadata["slice_start"] + start + i, sample)
            self.reservoir.put(slot, item)

    @torch.inference_mode()
    def finish(self):
        rows, groups = [], defaultdict(list)
        for number, (case, layer, sample) in enumerate(self.reservoir.items, 1):
            stats = self.metrics(sample)
            source = "kspace" if sample.raw else "image"
            groups[source].append(stats)
            rows.append(
                dict(
                    epoch=self.epoch,
                    model=self.model_name,
                    sample=number,
                    source=source,
                    case_number=case,
                    slice=layer,
                    family=sample.op.family,
                    sx=sample.op.sx,
                    sy=sample.op.sy,
                    cutoff=sample.op.cutoff if sample.op.family == "F" else None,
                    **stats,
                )
            )
        self.reservoir.items.clear()
        summaries = []
        for source, items in groups.items():
            summary = dict(
                epoch=self.epoch, model=self.model_name, source=source, samples=len(items)
            )
            for key in items[0]:
                values = [r[key] for r in items if r[key] is not None]
                summary[key] = fmean(values) if values else None
            summaries.append(summary)
            print(
                f"{self.folder} {source}: n={len(items)} base_rmse={summary['base_rmse']:.6g} "
                f"sr_rmse={summary['sr_rmse']:.6g}",
                flush=True,
            )
        append_rows(self.root / "metrics.csv", rows)
        append_rows(self.root / "summary.csv", summaries)


class ProbeSuite:
    """Each plugin owns its sample copies and quota. All see one validation forward."""

    def __init__(self, output, name, seed, debug):
        self.probes = []
        if debug.model_probes.enabled:
            self.probes.append(ValidationProbes(output, name, seed, debug.model_probes))
        if debug.deep_probes.enabled:
            from .deep import DeepValidationProbes

            self.probes.append(DeepValidationProbes(output, name, seed, debug.deep_probes))

    def start(self, epoch, last):
        self.active = [p for p in self.probes if p.start(epoch, last)]
        return self if self.active else None

    def capture(self, *args):
        for probe in self.active:
            probe.capture(*args)

    def finish(self):
        for probe in self.active:
            probe.finish()
