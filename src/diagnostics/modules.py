"""Sample real training calls and optimizer transitions without retaining feature maps."""

import math
from collections import Counter
from contextlib import ExitStack
from fnmatch import fnmatchcase
from functools import partial, singledispatch

import torch
from torch import nn

from ..models.common import ResidualBlock
from ..models.ip001 import Relay
from .tables import append_rows


@singledispatch
def call_label(model, name, op, call):
    """Optional model-specific name. Call numbers always restart at each forward."""
    return None


@call_label.register
def _relay(model: Relay, name, op, call):
    if name.split(".")[0] == "gate":
        return "gate"
    order = []
    if op.sx > 1:
        order.append("u")
    if op.sy > 1:
        order.append("v")
    if len(order) == 2:
        if model.fusion != "yx":
            order.append("c1")
        if model.fusion != "xy":
            order.append("c2")
    return order[call - 1] if call <= len(order) else None


def _selected(model, options, *, parameters=False):
    if not options.enabled:
        return {}
    selected = {}
    for name, module in model.named_modules():
        if not name or type(module) in (nn.Sequential, nn.ModuleList, nn.ModuleDict):
            continue
        if parameters and not any(p.requires_grad for p in module.parameters()):
            continue
        if any(fnmatchcase(name, pattern) for pattern in options.modules):
            selected[name] = module
    if not selected:
        raise ValueError(f"No eligible modules match {options.modules}")
    return selected


def selected_modules(model, debug):
    """Resolve both filters, also used by output-free train/overfit preflight."""
    return _selected(model, debug.activations), _selected(
        model, debug.module_updates, parameters=True
    )


def _finite(value):
    return value if math.isfinite(value) else None


def _relative(delta, norm):
    return _finite(delta / norm) if norm and delta is not None else None


def _peak(rows, key):
    return max((r[key] for r in rows if r[key] is not None), default=None)


def _publish(root, rows, summary):
    if rows:
        root.mkdir(exist_ok=True, parents=True)
        append_rows(root / "metrics.csv", rows)
        append_rows(root / "summary.csv", [summary])


class ActivationTrace:
    def __init__(self, root, modules, samples, at):
        self.root, self.modules, self.samples, self.at = root, modules, samples, at
        self.forward_number = 0
        self.rows = []

    def forward(self, model, base, op, spacing):
        self.forward_number += 1
        calls, stats = Counter(), []
        task = "x" if op.sy == 1 else "y" if op.sx == 1 else "xy"

        @torch.no_grad()
        def observe(name, module, inputs, output):
            if not isinstance(output, torch.Tensor) or output.ndim < 2 or not output.numel():
                return
            calls[name] += 1
            y = output.detach()[: self.samples].float()
            x = inputs[0] if inputs and isinstance(inputs[0], torch.Tensor) else None
            x = x.detach()[: self.samples].float() if x is not None and x.ndim else None
            empty = y.new_tensor(math.nan)
            # Reduce on device, synchronize only once per forward. No live graph escapes.
            variance = y.var(dim=(0, *range(2, y.ndim)), unbiased=False)
            residual = isinstance(module, ResidualBlock) and x is not None and x.shape == y.shape
            numbers = dict(
                input_rms=x.square().mean().sqrt() if x is not None else empty,
                mean=y.mean(),
                std=y.std(unbiased=False),
                rms=y.square().mean().sqrt(),
                abs_max=y.abs().amax(),
                zero_fraction=(y == 0).float().mean(),
                channel_var_mean=variance.mean(),
                channel_var_min=variance.min(),
                constant_channels=(variance == 0).sum(),
                residual_rms=(y - x).square().mean().sqrt() if residual else empty,
                nan_count=y.isnan().sum(),
                inf_count=y.isinf().sum(),
            )
            stats.append(numbers)
            self.rows.append(
                dict(
                    **self.at,
                    forward=self.forward_number,
                    task=task,
                    family=op.family,
                    cutoff=op.cutoff if op.family == "F" else None,
                    sx=op.sx,
                    sy=op.sy,
                    module=name,
                    kind=type(module).__name__,
                    call=calls[name],
                    branch=call_label(model, name, op, calls[name]),
                    samples=len(y),
                    channels=y.size(1),
                    shape="x".join(map(str, y.shape[1:])),
                    dtype=str(output.dtype),
                )
            )

        with ExitStack() as hooks:
            for name, module in self.modules.items():
                hooks.callback(module.register_forward_hook(partial(observe, name)).remove)
            prediction = model(base, op, spacing)
        if stats:
            packed = torch.stack([torch.stack(list(record.values())) for record in stats])
            for row, values in zip(self.rows[-len(stats) :], packed.tolist()):
                row.update(zip(stats[0], map(_finite, values)))
                for key in ("nan_count", "inf_count", "constant_channels"):
                    row[key] = int(row[key])
                if row["nan_count"] or row["inf_count"]:
                    for key in stats[0]:
                        if key not in ("input_rms", "nan_count", "inf_count"):
                            row[key] = None
                row["output_to_input"] = _relative(row["rms"], row["input_rms"])
                row["residual_to_input"] = _relative(row["residual_rms"], row["input_rms"])
            # The training loss may abort before this step reaches finish().
            bad = [r for r in self.rows[-len(stats) :] if r["nan_count"] or r["inf_count"]]
            if bad:
                self.root.mkdir(exist_ok=True, parents=True)
                append_rows(self.root / "nonfinite.csv", bad)
        return prediction

    def finish(self):
        _publish(
            self.root,
            self.rows,
            dict(
                **self.at,
                calls=len(self.rows),
                peak_rms=_peak(self.rows, "rms"),
                peak_abs=_peak(self.rows, "abs_max"),
                nonfinite_calls=sum(bool(r["inf_count"] or r["nan_count"]) for r in self.rows),
                all_zero_calls=sum(r["zero_fraction"] == 1 for r in self.rows),
            ),
        )


class ModuleUpdates:
    """Each group includes descendants. Shared parameters have only one snapshot."""

    def __init__(self, root, groups, at):
        self.root, self.groups, self.at = root, groups, at

    @torch.no_grad()
    def before_step(self, model, snapshots):
        names = set().union(*self.groups.values())
        self.params = {k: p for k, p in model.named_parameters() if k in names}
        self.before = {
            k: snapshots[k] if k in snapshots else p.detach().clone()
            for k, p in self.params.items()
        }
        self.grad = {k: p.grad.norm() for k, p in self.params.items() if p.grad is not None}

    @torch.no_grad()
    def after_step(self, skipped):
        # Compute per-tensor norms just once, including for overlapping parent groups.
        values = torch.stack(
            [
                torch.stack(
                    [
                        self.before[k].norm(),
                        (p - self.before[k]).norm(),
                        self.grad[k] if k in self.grad else p.new_zeros(()),
                    ]
                )
                for k, p in self.params.items()
            ]
        ).tolist()
        norms = dict(zip(self.params, values))
        self.before.clear()
        rows = []
        for module, keys in self.groups.items():
            weight, delta, grad = [_finite(math.hypot(*v)) for v in zip(*(norms[k] for k in keys))]
            active = [k for k in keys if k in self.grad]
            rows.append(
                dict(
                    **self.at,
                    module=module,
                    parameters=sum(self.params[k].numel() for k in keys),
                    tensors=len(keys),
                    grad_missing=len(keys) - len(active),
                    grad_zero=sum(norms[k][2] == 0 for k in active),
                    grad_nonfinite=sum(not math.isfinite(norms[k][2]) for k in active),
                    weight_norm=weight,
                    grad_norm=grad if active else None,
                    update_norm=delta,
                    relative_update=None if skipped else _relative(delta, weight),
                    amp_skipped=skipped,
                )
            )
        _publish(
            self.root,
            rows,
            dict(
                **self.at,
                modules=len(rows),
                amp_skipped=skipped,
                missing_modules=sum(r["grad_missing"] == r["tensors"] for r in rows),
                unchanged_modules=None if skipped else sum(r["update_norm"] == 0 for r in rows),
                max_relative_update=_peak(rows, "relative_update"),
            ),
        )


def _due(options, step):
    return options.enabled and (step == 1 or step % options.interval_steps == 0)


class ModuleDiagnostics:
    """Independent sampling schedules for forwards and optimizer steps."""

    def __init__(self, output, model, debug):
        self.root, self.debug = output / "debug", debug
        self.modules, selected = selected_modules(model, debug)
        names = {p: k for k, p in model.named_parameters() if p.requires_grad}
        self.groups = {
            name: tuple(names[p] for p in mod.parameters() if p in names)
            for name, mod in selected.items()
        }

    def begin_step(self, epoch, step):
        at = dict(epoch=epoch, step=step)
        activations = updates = None
        if _due(self.debug.activations, step):
            activations = ActivationTrace(
                self.root / "activations", self.modules, self.debug.activations.samples, at
            )
        if _due(self.debug.module_updates, step):
            updates = ModuleUpdates(self.root / "module_updates", self.groups, at)
        return activations, updates
