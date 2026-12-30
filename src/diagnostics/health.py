"""Step/epoch telemetry, separate from optimizer state and model-selection metrics."""

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..config.settings import Health


def _append(path, rows):
    if not rows:
        return
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not stream.tell():
            writer.writeheader()
        writer.writerows(rows)


def _ratio(a, b):
    return a / b if b else None


class LossTotals:
    """Each task loss is measured *before* division by the number of tasks."""

    def __init__(self):
        self.sums = Counter()
        self.counts = Counter()

    def add(self, task, terms, size):
        for key, number in terms.items():
            name = "loss_" + task + ("_" + key if key else "")
            self.sums[name] += number * size
            self.counts[name] += size
            if key:
                self.sums[key] += number * size
                self.counts[key] += size
        if "aux" in terms:
            self.sums["weighted"] += (terms[""] - terms["rec"]) * size

    def row(self):
        # A missing target (RSS, disabled supervision or absent branch) is blank.
        def mean(key):
            return _ratio(self.sums[key], self.counts[key])

        # Only the weighted contribution includes unsupervised slices in its
        # denominator. It can be added to reconstruction even in mixed cohorts.
        result = dict(
            loss_reconstruction=mean("rec"),
            loss_auxiliary=mean("aux"),
            loss_auxiliary_weighted=_ratio(self.sums["weighted"], self.counts["rec"])
            if self.counts["aux"]
            else None,
        )
        components = ("u", "v", "c1", "c2", "corner")
        for key in components:
            result["loss_" + key] = mean(key)
        for task in ("x", "y", "xy"):
            for key in ("", "rec", "aux", *components):
                name = "loss_" + task + ("_" + key if key else "")
                result[name] = mean(name)
        return result


class HealthMonitor:
    """One instance per run. Keep detached scalars and occasional parameter snapshots."""

    def __init__(self, output: Path, options: "Health"):
        self.options = options
        self.root = output / "debug" / "health"
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = self.root / "warnings.jsonl"
        self.events.touch()
        self.streak = Counter()

    def begin_epoch(self, epoch):
        self.epoch = epoch
        self.losses = LossTotals()
        self.counts = Counter()
        self.peak = 0.0
        self.peak_abs = 0.0

    def begin_step(self, step):
        self.step = step
        self.check_update = self.options.parameter_updates and (
            step == 1 or step % self.options.update_interval_steps == 0
        )
        self.sample = (
            self.check_update or step == 1 or step % self.options.interval_steps == 0
        )
        self.batch = LossTotals()
        self.values = []
        self.outputs = []
        self.before = {}

    def _event(self, code, level="WARNING", **context):
        record = dict(
            epoch=self.epoch, step=self.step, level=level, code=code, **context
        )
        with self.events.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(
            f"[{level}] epoch={self.epoch} step={self.step} {code} {context}",
            flush=True,
        )
        if level == "ERROR":
            raise FloatingPointError(code)

    @torch.no_grad()
    def observe(self, op, base, prediction, ref, loss, details):
        task = "x" if op.sy == 1 else "y" if op.sx == 1 else "xy"
        if not torch.isfinite(loss):
            self._event("nonfinite_loss", "ERROR", task=task)
        if not loss.requires_grad:
            self._event("detached_loss", "ERROR", task=task)
        if details is not None:
            terms = {"": loss.detach(), **details}
            values = dict(zip(terms, torch.stack(list(terms.values())).tolist()))
            self.losses.add(task, values, len(ref))
            self.batch.add(task, values, len(ref))
        self.values.append((loss.detach(), len(ref)))
        if self.sample:
            pred = prediction.detach().float()
            self.outputs.append(
                torch.stack(
                    [
                        pred.amin(),
                        pred.amax(),
                        pred.std(unbiased=False),
                        (pred - base).square().mean(),
                        (base - ref).abs().mean(),
                        (pred - ref).abs().mean(),
                    ]
                )
            )

    def _warn_repeated(self, code, condition, **context):
        key = (code, tuple(context.items()))
        self.streak[key] = self.streak[key] + 1 if condition else 0
        if self.streak[key] == 3:
            self._event(code, **context)

    @torch.no_grad()
    def before_step(self, model, scaled):
        params = {k: p for k, p in model.named_parameters() if p.requires_grad}
        grads = {k: p.grad for k, p in params.items() if p.grad is not None}
        if not grads:
            self._event("all_gradients_missing", "ERROR")
        # Reduce on device. No backward hooks, full gradient copies or per-layer syncs.
        norms = torch.stack([g.norm() for g in grads.values()])
        peaks = torch.stack([g.abs().amax() for g in grads.values()])
        l2, maximum = torch.stack([norms, peaks]).tolist()
        bad = [name for name, value in zip(grads, maximum) if not math.isfinite(value)]
        if bad and not scaled:
            self._event("nonfinite_gradient", "ERROR", parameters=bad)
        norm = math.hypot(*l2)
        if not math.isfinite(norm) and not bad:
            self._event("gradient_norm_overflow", "ERROR")
        self.grad = {
            "grad_norm": None if bad else norm,
            "grad_max": None if bad else max(maximum),
            "grad_missing": len(params) - len(grads),
            "grad_zero": maximum.count(0),
            "grad_nonfinite": len(bad),
        }
        if bad:
            self._event("amp_nonfinite_gradient", "INFO", parameters=bad)
        else:
            self.counts["valid"] += 1
            self.counts["sum"] += norm
            self.peak = max(self.peak, norm)
            self.peak_abs = max(self.peak_abs, max(maximum))
            self._warn_repeated("zero_global_gradient", norm == 0)
        self.counts["missing"] += self.grad["grad_missing"]
        self.counts["zero"] += self.grad["grad_zero"]
        self.counts["bad"] += len(bad)
        if self.sample and self.options.module_gradients:
            self._modules(params, dict(zip(grads, l2)))
        if self.check_update:
            self.before = {k: p.detach().clone() for k, p in params.items()}

    def _modules(self, params, norms):
        groups = defaultdict(list)
        for name in params:
            groups[name.rpartition(".")[0] or "(root)"].append(name)
        rows = []
        for module, names in groups.items():
            missing = [k for k in names if k not in norms]
            zero = [k for k in names if norms.get(k) == 0]
            norm = math.hypot(*(norms[k] for k in names if k in norms))
            rows.append(
                dict(
                    epoch=self.epoch,
                    step=self.step,
                    module=module,
                    grad_norm=norm
                    if math.isfinite(norm) and len(missing) < len(names)
                    else None,
                    missing="|".join(missing),
                    zero="|".join(zero),
                )
            )
            # Projected biases can be identically zero. Warn on a whole module
            # remaining inactive, never on a single zero/absent bias.
            self._warn_repeated(
                "module_inactive", len(missing) + len(zero) == len(names), module=module
            )
        _append(self.root / "modules.csv", rows)

    @torch.no_grad()
    def after_step(self, model, optimizer, clip_norm, clip, skipped):
        checks = torch.stack([torch.isfinite(p).all() for p in model.parameters()])
        if not checks.all():
            bad = [
                k
                for (k, _), ok in zip(model.named_parameters(), checks.tolist())
                if not ok
            ]
            self._event("nonfinite_parameter", "ERROR", parameters=bad)
        self.counts["skips"] += skipped
        self._warn_repeated("repeated_amp_skips", skipped)
        clipped = None
        if clip is not None and not skipped:
            clipped = bool(clip_norm > clip)
            self.counts["clips"] += clipped
            self.counts["clip_checks"] += 1
        relative = None
        if self.check_update:
            after = dict(model.named_parameters())
            magnitude = torch.stack([v.norm() for v in self.before.values()]).norm()
            delta = torch.stack(
                [(after[k] - v).norm() for k, v in self.before.items()]
            ).norm()
            self.before.clear()
            relative = float(delta / (magnitude + 1e-12))
            if not skipped:
                self.counts["updates"] += 1
                self.counts["relative"] += relative
                self._warn_repeated("no_parameter_change", relative == 0)
        if not self.sample and not skipped:
            return
        row = dict(
            epoch=self.epoch,
            step=self.step,
            lr=optimizer.param_groups[0]["lr"],
            loss_total=float(torch.stack([v * n for v, n in self.values]).sum())
            / sum(n for _, n in self.values),
            **self.grad,
            clipped=clipped,
            amp_skipped=skipped,
            update_ratio=relative,
        )
        output = dict.fromkeys(
            [
                "prediction_min",
                "prediction_max",
                "prediction_std",
                "residual_rms",
                "input_mae",
                "prediction_mae",
                "improvement",
            ]
        )
        if self.outputs:
            stats = torch.stack(self.outputs)
            sizes = stats.new_tensor([n for _, n in self.values])
            means = (stats * sizes[:, None]).sum(0) / sizes.sum()
            _, _, std, mse, baseline, sr = means.tolist()
            output.update(
                prediction_min=float(stats[:, 0].min()),
                prediction_max=float(stats[:, 1].max()),
                prediction_std=std,
                residual_rms=math.sqrt(mse),
                input_mae=baseline,
                prediction_mae=sr,
                improvement=1 - sr / baseline if baseline else None,
            )
            self._warn_repeated("constant_prediction", std == 0 and sr > 0)
            self._warn_repeated("unchanged_input", mse == 0 and baseline > 0)
        row.update(output)
        if self.options.loss_breakdown:
            row.update(self.batch.row())
        _append(self.root / "steps.csv", [row])

    def finish_epoch(self, stats):
        c = self.counts
        row = dict(
            epoch=self.epoch,
            steps=stats["steps"],
            slices=stats["slices"],
            lr=stats.get("lr"),
            loss_total=stats["loss"],
            grad_norm_mean=_ratio(c["sum"], c["valid"]),
            grad_norm_max=self.peak if c["valid"] else None,
            grad_abs_max=self.peak_abs if c["valid"] else None,
            grad_missing=c["missing"],
            grad_zero=c["zero"],
            grad_nonfinite=c["bad"],
            clip_ratio=_ratio(c["clips"], c["clip_checks"]),
            amp_skipped_steps=c["skips"],
            update_ratio_mean=_ratio(c["relative"], c["updates"]),
        )
        if self.options.loss_breakdown:
            row.update(self.losses.row())
        _append(self.root / "epochs.csv", [row])
        if c["clip_checks"] >= 3 and row["clip_ratio"] > 0.8:
            self._event("frequent_clipping", fraction=row["clip_ratio"])
        print(
            f"Health: epoch={self.epoch} peak_grad={self.peak:.5g} "
            f"clipped={c['clips']} amp_skips={c['skips']}",
            flush=True,
        )
