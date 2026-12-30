"""Compare objectives on a small, fixed training view and a disposable CPU replica."""

import math
from dataclasses import replace
from itertools import combinations

import torch

from ..models import build_model
from ..training import loss
from .fixed import fixed_batches
from .predictions import isolated_rng
from .tables import append_rows


def _norm(grads):
    value = math.hypot(*(g.double().norm().item() for g in grads))
    return value if math.isfinite(value) else None


def compare(left, right):
    """A parameter unused by one objective is excluded from both norms."""
    keys = [key for key in left if key in right]
    a, b = _norm(left[k] for k in keys), _norm(right[k] for k in keys)
    cosine = None
    if not keys:
        status = "no_shared_parameters"
    elif a is None or b is None:
        status = "nonfinite"
    elif not a or not b:
        status = "zero_norm"
    else:
        dot = math.fsum((left[k].double() * right[k].double()).sum().item() for k in keys)
        cosine = max(-1.0, min(1.0, dot / (a * b)))
        status = "ok"
    return dict(
        shared_tensors=len(keys),
        left_norm=a,
        right_norm=b,
        cosine=cosine,
        negative=cosine < 0 if cosine is not None else None,
        status=status,
    )


def _gradients(model, batch, auxiliary, components):
    """Differentiate the same losses used in training. Free each task graph here."""
    pred = model(batch.base, batch.op, batch.spacing)
    parts = {}
    total = loss(pred, batch.ref, batch.targets, auxiliary, batch.op, objectives=parts)
    if "aux" not in parts:
        parts = {}  # rec and total are identical, including for RSS
    elif not components:
        parts = {key: parts[key] for key in ("rec", "aux")}
    parts["total"] = total
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    result = {}
    for name, objective in parts.items():
        grads = {}
        if objective.requires_grad and params:
            values = torch.autograd.grad(
                objective, tuple(params.values()), retain_graph=name != "total", allow_unused=True
            )
            grads = {k: g for k, g in zip(params, values) if g is not None}
        result[name] = (objective.item(), grads)
    return result


def _fixed(train, op, config, samples):
    if config.train_scales:
        scale = config.train_scales[0]
        op = replace(op, sx=scale, sy=scale)
    if config.random_cutoff:
        op = replace(op, cutoff=sum(config.random_cutoff) / 2)
    return fixed_batches(train[:1], op, replace(config, batch_size=samples), sample_limit=samples)


class GradientConflicts:
    def __init__(self, output, options, spec, train, op, config):
        self.root = output / "debug" / "gradient_conflict"
        self.options, self.spec = options, spec
        self.train, self.op, self.config = train, op, config
        self.batches = None

    def sample(self, model, index, last, *, overfit=False):
        interval = self.options.interval_steps if overfit else self.options.interval_epochs
        if index not in (1, last) and index % interval:
            return
        device = next(model.parameters()).device
        with isolated_rng(device), torch.enable_grad():
            if self.batches is None:
                self.batches = _fixed(self.train, self.op, self.config, self.options.samples)
            replica = build_model(**self.spec).cpu().float().eval()
            replica.load_state_dict(model.state_dict())
            trainable = {k for k, p in model.named_parameters() if p.requires_grad}
            for key, p in replica.named_parameters():
                p.requires_grad_(key in trainable)
            at = dict(epoch=1 if overfit else index, step=index if overfit else None)
            self._record(replica, at)

    def _record(self, model, at):
        b = self.batches[-1]  # xy defines the reference grid for all three tasks
        common = dict(
            **at,
            source="kspace" if b.raw else "image",
            case_number=1,
            first_slice=b.first_slice,
            samples=len(b.ref),
            family=b.op.family,
            sx=b.op.sx,
            sy=b.op.sy,
            cutoff=b.op.cutoff if b.op.family == "F" else None,
            rotated=b.rotated,
            height=b.ref.size(-2),
            width=b.ref.size(-1),
        )
        objectives, pairs, totals = [], [], {}
        combined = {"rec": {}, "aux": {}}

        def add(kind, task, left, right, grads):
            pairs.append(
                dict(
                    **common,
                    kind=kind,
                    task=task,
                    left=left,
                    right=right,
                    **compare(grads[left], grads[right]),
                )
            )

        for batch in self.batches:
            task = "x" if batch.op.sy == 1 else "y" if batch.op.sx == 1 else "xy"
            values = _gradients(
                model, batch, self.config.auxiliary, self.options.include_components
            )
            gradients = {}
            for key, (value, grads) in values.items():
                gradients[key] = grads
                objectives.append(
                    dict(
                        **common,
                        task=task,
                        objective=key,
                        loss=value if math.isfinite(value) else None,
                        tensors=len(grads),
                        grad_norm=_norm(grads.values()) if grads else None,
                    )
                )
            totals[task] = gradients["total"]
            if len(self.batches) > 1:
                # A task without auxiliary supervision still contributes its reconstruction.
                for key in ("rec", "aux"):
                    fallback = gradients["total"] if key == "rec" else {}
                    for name, g in gradients.get(key, fallback).items():
                        scaled = g / len(self.batches)
                        combined[key][name] = combined[key].get(name, 0) + scaled
            if "aux" in gradients:
                add("loss", task, "rec", "aux", gradients)
                parts = [k for k in gradients if k not in ("rec", "aux", "total")]
                for left, right in combinations(parts, 2):
                    add("component", task, left, right, gradients)
        for left, right in combinations(totals, 2):
            add("task", None, left, right, totals)
        if combined["aux"]:
            add("loss", "all", "rec", "aux", combined)
        summary = dict(**common, objectives=len(objectives))
        for kind in ("task", "loss", "component"):
            group = [p for p in pairs if p["kind"] == kind]
            cosines = [p["cosine"] for p in group if p["cosine"] is not None]
            summary.update(
                {
                    kind + "_valid": len(cosines),
                    kind + "_undefined": len(group) - len(cosines),
                    kind + "_negative": sum(c < 0 for c in cosines),
                    kind + "_min_cosine": min(cosines, default=None),
                }
            )
        self.root.mkdir(parents=True, exist_ok=True)
        append_rows(self.root / "objectives.csv", objectives)
        append_rows(self.root / "pairs.csv", pairs)
        append_rows(self.root / "summary.csv", [summary])
