"""Paired whole-sequence evaluation, separate from the formal model-selection report."""

import hashlib
from collections import defaultdict
from statistics import median

from ..evaluation import evaluate, patient_key
from ..metrics import score, summarize
from .predictions import isolated_inference
from .tables import append_rows, label

METRICS = ("fg_nrmse", "psnr_db", "ssim", "mae", "fg_psnr_db", "corner_rmse", "known_rmse")


def select_patients(cases, seed, count):
    """Stable patient-level selection, independent of case order and global RNGs."""
    if any(case.split != "train" for case in cases):
        raise ValueError("Train Eval accepts training cases only")
    keys = [patient_key(case.subject) for case in cases]
    ranked = sorted(set(keys), key=lambda k: hashlib.sha256(f"{seed}:{k}".encode()).digest())
    selected = set(ranked[:count])
    return [(i, case) for i, (key, case) in enumerate(zip(keys, cases), 1) if key in selected]


def _values(values, baseline):
    result = {k: values.get(k) for k in METRICS}
    for k in METRICS:
        new, old = values.get(k), baseline.get(k)
        result["base_" + k] = old
        result["delta_" + k] = (
            (0.0 if new == old else new - old) if old is not None and new is not None else None
        )
    old = baseline.get("fg_nrmse")
    result["fg_nrmse_improvement"] = 1 - values["fg_nrmse"] / old if old else None
    return result


def _reduce(rows, field):
    return summarize([dict(subject=r["subject"], metrics=r[field]) for r in rows])


class CohortLog:
    """One fixed split. Only the scalar baseline is cached, never the volumes."""

    def __init__(self, root, split, numbered, options, model_name):
        self.root, self.split, self.options = root, split, options
        self.numbers, self.cases = zip(*numbered)
        self.model_name = model_name
        self.baselines = {}
        self.root.mkdir(exist_ok=True, parents=True)

    def start(self, epoch):
        self.epoch = epoch
        self.rows = []
        return self

    def needs_input(self, index):
        return self.options.baseline and index not in self.baselines

    def skip(self, index, case, volume, op):
        # Training may use only patches or a different set of random scales.
        # Report incompatible full grids without changing the fixed operator.
        if self.split == "val":
            return False
        h, w = volume.images.shape[-2:]
        reason = None
        if h % op.sy or w % op.sx:
            reason = "fixed_scale"
        elif self.model_name == "haar" and (h % 2 or w % 2):
            reason = "haar_grid"
        elif min(h, w) < 11:
            reason = "ssim_grid"
        elif not volume.images.abs().amax():
            reason = "empty_foreground"
        if reason:
            append_rows(
                self.root / "excluded.csv",
                [
                    dict(
                        epoch=self.epoch,
                        split=self.split,
                        case_number=self.numbers[index - 1],
                        subject=patient_key(case.subject),
                        reason=reason,
                    )
                ],
            )
            print(f"Train Eval skipped case {self.numbers[index-1]} ({reason})", flush=True)
        return reason is not None

    def record(self, index, case, row, pred, ref, op, metric_op, lifted, scale):
        g = row["grid"]
        _, h, w = g["shape_shw"]
        dx, dy = g["spacing_xy"]
        identity = dict(
            split=self.split,
            case_number=self.numbers[index - 1],
            subject=row["subject"],
            dataset=label(case.dataset_label),
            modality=label(case.modality),
            source="kspace" if metric_op.family == "M" else "image",
            slices=g["slices"],
            slice_start=g["slice_start"],
            height=h,
            width=w,
            dx=dx,
            dy=dy,
            family=op.family,
            cutoff=op.cutoff if op.family == "F" else None,
            sx=op.sx,
            sy=op.sy,
            lr_scale=row["lr_scale"],
            reference_id=row["reference_id"],
            observation_id=row["observation_id"],
        )
        values = dict(row["metrics"], mae=float((pred - ref).abs().mean()))
        base = {}
        if self.options.baseline:
            if lifted is not None:
                # Match predict()'s return to physical units then score in LR units.
                image = lifted.mul_(scale).div_(scale)
                base = score(image, ref, metric_op)
                base["mae"] = float((image - ref).abs().mean())
                self.baselines[index] = (identity, base)
                append_rows(
                    self.root / "baseline.csv", [{**identity, **{k: base.get(k) for k in METRICS}}]
                )
            cached, base = self.baselines[index]
            if cached != identity:
                raise ValueError(f"{self.split} #{index} changed during paired evaluation")
        self.rows.append(dict(subject=row["subject"], identity=identity, metrics=values, base=base))

    def finish(self):
        rows = self.rows
        if not rows:
            return
        actual = _reduce(rows, "metrics")
        baseline = _reduce(rows, "base")
        groups = defaultdict(list)
        for r in rows:
            groups[r["subject"]].append(r["identity"])
        patients = []
        for subject, scans in groups.items():
            patients.append(
                dict(
                    epoch=self.epoch,
                    split=self.split,
                    subject=subject,
                    sequences=len(scans),
                    slices=sum(s["slices"] for s in scans),
                    **{
                        k: "|".join(sorted({s[k] for s in scans}))
                        for k in ("dataset", "modality", "source")
                    },
                    **_values(actual["patients"][subject], baseline["patients"][subject]),
                )
            )
        if self.options.per_patient:
            append_rows(
                self.root / "sequences.csv",
                [
                    dict(epoch=self.epoch, **r["identity"], **_values(r["metrics"], r["base"]))
                    for r in rows
                ],
            )
            append_rows(self.root / "patients.csv", patients)
        deltas = [p["delta_fg_nrmse"] for p in patients if p["delta_fg_nrmse"] is not None]
        ratios = [
            p["fg_nrmse_improvement"] for p in patients if p["fg_nrmse_improvement"] is not None
        ]
        summary = dict(
            epoch=self.epoch,
            split=self.split,
            patients=len(patients),
            sequences=len(rows),
            excluded=len(self.cases) - len(rows),
            **_values(actual["mean"], baseline["mean"]),
            improved=sum(v < 0 for v in deltas) if deltas else None,
            worse=sum(v > 0 for v in deltas) if deltas else None,
            tied=deltas.count(0) if deltas else None,
            median_patient_improvement=median(ratios) if ratios else None,
            best_subject=min(patients, key=lambda p: p["delta_fg_nrmse"])["subject"]
            if deltas
            else None,
            worst_subject=max(patients, key=lambda p: p["delta_fg_nrmse"])["subject"]
            if deltas
            else None,
            median_delta=median(deltas) if deltas else None,
            best_delta=min(deltas, default=None),
            worst_delta=max(deltas, default=None),
        )
        append_rows(self.root / "summary.csv", [summary])
        print(
            f"{self.split} patients={len(patients)} fg_nrmse={summary['fg_nrmse']:.6g}"
            + (f" base={summary['base_fg_nrmse']:.6g}" if deltas else ""),
            flush=True,
        )


class EvaluationMonitor:
    def __init__(self, output, train, val, config, op, model_name, debug):
        root = output / "debug" / "evaluation"
        options = debug.evaluation
        self.validation = CohortLog(root, "val", list(enumerate(val, 1)), options, model_name)
        self.train = None
        self.cfg, self.op = config, op
        if debug.train_eval.enabled:
            numbered = select_patients(train, config.seed, debug.train_eval.patients)
            self.train = CohortLog(root, "train_eval", numbered, options, model_name)
            self.interval = debug.train_eval.interval_epochs
            append_rows(
                root / "train_selection.csv",
                [
                    dict(
                        case_number=i,
                        subject=patient_key(c.subject),
                        dataset=label(c.dataset_label),
                        modality=label(c.modality),
                    )
                    for i, c in numbered
                ],
            )

    def train_eval(self, epoch, model, policy=None):
        if self.train is None or (epoch not in (1, self.cfg.epochs) and epoch % self.interval):
            return
        with isolated_inference(model):
            evaluate(
                model,
                self.train.cases,
                self.op,
                self.cfg.batch_size,
                self.cfg.central,
                audit=self.train.start(epoch),
                policy=policy,
            )
