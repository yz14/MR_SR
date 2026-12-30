"""Observe the actual training draw. No repeated degradation or random sampling."""

import json
import math
from collections import Counter, defaultdict
from statistics import median

import numpy as np
import torch

from ..evaluation import patient_key
from .tables import append_rows, label


def _task(op):
    return "x" if op.sy == 1 else "y" if op.sx == 1 else "xy"


def _stats(key, values):
    if not len(values):
        return dict.fromkeys(key + "_" + k for k in ("min", "median", "max", "mean"))
    return {
        key + "_min": min(values),
        key + "_median": median(values),
        key + "_max": max(values),
        key + "_mean": sum(values) / len(values),
    }


class Intensities:
    """Pool pixel moments across batches. Bound the quantile sample per volume."""

    def __init__(self, slices):
        self.limit = max(1, 65536 // slices)
        self.parts = []
        self.points = []

    def add(self, tensor):
        x = tensor.detach().float()
        var, mean = torch.var_mean(x, unbiased=False)
        self.parts.append((x.numel(), torch.stack((mean, var, x.amin(), x.amax()))))
        pixels = x.flatten(1)
        stride = math.ceil(pixels.shape[1] / self.limit)
        # A contiguous crop can be a view of the whole lifted volume.
        self.points.append(
            pixels[:, stride // 2 :: stride].clone(memory_format=torch.contiguous_format)
        )

    def row(self, key):
        counts = np.array([n for n, _ in self.parts], dtype=np.float64)
        means, variances, lows, highs = (
            torch.stack([a for _, a in self.parts]).cpu().double().numpy().T
        )
        avg = np.average(means, weights=counts)
        var = np.average(variances + (means - avg) ** 2, weights=counts)
        samples = torch.cat(self.points).cpu().numpy()
        p01, p50, p99 = np.percentile(samples, [1, 50, 99])
        return {
            key + "_" + name: value
            for name, value in dict(
                min=lows.min(),
                max=highs.max(),
                mean=avg,
                std=math.sqrt(var),
                p01=p01,
                p50=p50,
                p99=p99,
                quantile_pixels=samples.size,
            ).items()
        }


def _summary(rows):
    n = sum(r["slices"] for r in rows)
    size = sum(r["input_pixels"] for r in rows)
    noisy = sum(r["noisy"] for r in rows)
    counts = Counter(f"{r['sx']}x{r['sy']}" for r in rows)
    mse = sum(r["input_mse"] * r["input_pixels"] for r in rows) / size
    result = dict(
        sequences=len(rows),
        slices=n,
        patients=len({r["subject"] for r in rows}),
        scale_counts=json.dumps(counts, sort_keys=True),
        **_stats("cutoff", [r["cutoff"] for r in rows if r["cutoff"] is not None]),
        **_stats("scale", [r["scale"] for r in rows]),
        noisy=noisy,
        noise_rate=noisy / n,
        mean_relative_noise=sum(r["relative_noise_mean"] * r["slices"] for r in rows) / n,
        mean_sigma=sum(r["sigma_mean"] * r["slices"] for r in rows) / n,
        blank_slices=sum(r["blank_slices"] for r in rows),
        empty_windows=sum(r["empty_windows"] for r in rows),
        low_foreground_rate=sum(r["low_foreground"] for r in rows) / n,
        foreground_fraction=sum(r["foreground_fraction"] * r["slices"] for r in rows) / n,
        input_mae=sum(r["input_mae"] * r["input_pixels"] for r in rows) / size,
        input_psnr_db=-10 * math.log10(mse) if mse else math.inf,
    )
    for k in ("flip_x", "flip_y", "rotate90"):
        result[k] = sum(r[k] for r in rows)
        result[k + "_rate"] = result[k] / len(rows)
    return result


class AugmentationMonitor:
    """Keep one sequence's bounded statistics and epoch-level scalar rows only."""

    def __init__(self, output, options):
        self.root = output / "debug" / "augmentation"
        self.root.mkdir(parents=True, exist_ok=True)
        self.threshold = options.low_foreground_fraction
        self.save_windows = options.save_windows

    def begin_epoch(self, epoch):
        self.epoch = epoch
        self.rows = []

    @torch.no_grad()
    def begin_case(self, number, case, volume, geometry, selected, observations):
        hr = volume.images
        n = len(hr)
        self.identity = dict(
            epoch=self.epoch,
            case_number=number,
            subject=patient_key(case.subject),
            dataset=label(case.dataset_label),
            modality=label(case.modality),
            source="kspace" if volume.kspace is not None else "image",
        )
        self.windows = []
        self.noise = {}
        self.fractions = []
        self.tasks = {}
        self.peak = float(hr.abs().amax())
        foreground = hr.abs() > self.peak * 0.05
        hr_stats = Intensities(n)
        hr_stats.add(hr)
        common = dict(
            **self.identity,
            slices=n,
            height=hr.shape[-2],
            width=hr.shape[-1],
            dx=volume.spacing[0],
            dy=volume.spacing[1],
            family=selected.family,
            sx=selected.sx,
            sy=selected.sy,
            cutoff=selected.cutoff if selected.family == "F" else None,
            flip_x=int("flip_x" in geometry),
            flip_y=int("flip_y" in geometry),
            rotate90=int("rotate90" in geometry),
            blank_slices=int((~foreground.flatten(1).any(1)).sum()),
            hr_foreground_fraction=int(foreground.sum()) / foreground.numel(),
            **hr_stats.row("hr"),
        )
        for obs in observations:
            op = obs.op
            task = _task(op)
            lr_stats = Intensities(n)
            lr_stats.add(obs.low)
            level, sigma = (
                [a.cpu().tolist() for a in obs.noise]
                if obs.noise is not None
                else ([0.0] * n, [0.0] * n)
            )
            if self.save_windows:
                self.noise[task + "_relative_noise"] = level
                self.noise[task + "_sigma"] = sigma
            info = dict(
                **common,
                task=task,
                task_sx=op.sx,
                task_sy=op.sy,
                scale=float(obs.scale),
                noisy=sum(x > 0 for x in sigma),
                nonzero_level=sum(x > 0 for x in level),
                **_stats("relative_noise", level),
                **_stats("sigma", sigma),
                **lr_stats.row("lr"),
            )
            self.tasks[task] = (info, Intensities(n), [])

    @torch.no_grad()
    def capture(self, base, target, *, observation, indices, offset, window, step, **_):
        # The same slices, geometry and HR window are used for every task.
        task = _task(observation.op)
        info, stats, errors = self.tasks[task]
        stats.add(base)
        delta = base.float() - target.float()
        errors.append((delta.numel(), torch.stack((delta.abs().mean(), delta.square().mean()))))
        if task != next(iter(self.tasks)):
            return
        y, x = window
        fractions = (target.abs() > 0.05 * self.peak / info["scale"]).float().mean(dim=(1, 2, 3))
        self.fractions.append(fractions)
        if not self.save_windows:
            return
        for i in indices.tolist():
            self.windows.append(
                dict(
                    **self.identity,
                    step=step,
                    slice=offset + i,
                    x=x.start,
                    y=y.start,
                    height=base.size(-2),
                    width=base.size(-1),
                    **{k: v[i] for k, v in self.noise.items()},
                )
            )

    def finish_case(self):
        fractions = torch.cat(self.fractions).cpu().tolist()
        for window, fraction in zip(self.windows, fractions):
            window.update(
                foreground_fraction=fraction, low_foreground=int(fraction <= self.threshold)
            )
        coverage = dict(
            batches=len(self.fractions),
            foreground_fraction=sum(fractions) / len(fractions),
            low_foreground=sum(f <= self.threshold for f in fractions),
            empty_windows=fractions.count(0.0),
        )
        records = []
        for info, stats, errors in self.tasks.values():
            weights = [n for n, _ in errors]
            values = torch.stack([v for _, v in errors]).cpu().double().numpy()
            mae, mse = np.average(values, axis=0, weights=weights)
            records.append(
                dict(
                    **info,
                    **coverage,
                    **stats.row("input"),
                    input_pixels=sum(weights),
                    input_mae=mae,
                    input_mse=mse,
                    input_psnr_db=-10 * math.log10(mse) if mse else math.inf,
                )
            )
        append_rows(self.root / "windows.csv", self.windows)
        append_rows(self.root / "sequences.csv", records)
        self.rows.extend(records)
        self.tasks.clear()
        self.fractions.clear()
        self.noise.clear()
        self.windows.clear()

    def finish_epoch(self):
        groups = defaultdict(list)
        for r in self.rows:
            groups[("all", "", "", "", r["task"])].append(r)
            groups[("source", r["dataset"], r["modality"], r["source"], r["task"])].append(r)
        append_rows(
            self.root / "epochs.csv",
            [
                dict(
                    epoch=self.epoch,
                    scope=scope,
                    dataset=d,
                    modality=m,
                    source=source,
                    task=task,
                    **_summary(rows),
                )
                for (scope, d, m, source, task), rows in groups.items()
            ],
        )
        self.rows.clear()
