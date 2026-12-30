"""Target-aware validation diagnostics. No oracle prediction enters evaluation."""

import math

import torch

from ..pilot import ceiling_db, error_budget, oracle_corner
from .probes import ValidationProbes, register_diagnostic, rms


DEEP_PROBES = {}


def register_deep_probe(*names):
    """Extend the shared residual and error budget with stable model-specific columns."""

    return register_diagnostic(DEEP_PROBES, *names)


def _cosine(a, b, *, centered=False):
    a, b = a.double().flatten(), b.double().flatten()
    if centered:
        a, b = a - a.mean(), b - b.mean()
    denom = float(a.norm() * b.norm())
    if not denom or not math.isfinite(denom):
        return None
    return max(-1.0, min(1.0, float(a.dot(b)) / denom))


def _alignment(prefix, estimate, target):
    ratio = cosine = None
    if estimate is not None and target is not None:
        scale = rms(target)
        ratio = rms(estimate) / scale if scale else None
        cosine = _cosine(estimate, target)
    return {prefix + "_rms_ratio": ratio, prefix + "_cosine": cosine}


def _gain_db(before, after):
    return 20 * math.log10(before / after) if before and after else None


@register_deep_probe("ip001", "adaptive", "xy", "yx", "three")
def component_analysis(sample, block):
    p, ref, op = sample.pred, sample.ref, sample.op
    truth = None if sample.raw else op.bands(ref)
    result = {}
    for key, field in (
        ("u", "horizontal"),
        ("v", "vertical"),
        ("c1", "corner"),
        ("c2", "corner"),
        ("corner", "corner"),
    ):
        target = getattr(truth, field) if truth is not None else None
        result.update(_alignment(key, getattr(p, key), target))
    result.update(
        dict.fromkeys(
            (
                "path_error_correlation",
                "best_path_rmse",
                "best_path_gain_db",
                "oracle_block",
                "oracle_c1_fraction",
                "oracle_rmse",
                "oracle_gain_db",
            )
        )
    )
    if truth is None or p.c1 is None or p.c2 is None:
        return result
    context = sample.base + p.u + p.v
    best = min(rms(context + c - ref) for c in (p.c1, p.c2))
    chosen, wins = oracle_corner(p.c1, p.c2, truth.corner, op, block)
    oracle = rms(context + chosen - ref)
    actual = rms(p.image - ref)
    result.update(
        path_error_correlation=_cosine(p.c1 - truth.corner, p.c2 - truth.corner, centered=True),
        best_path_rmse=best,
        best_path_gain_db=_gain_db(actual, best),
        oracle_block=block,
        oracle_c1_fraction=wins.float().mean().item(),
        oracle_rmse=oracle,
        oracle_gain_db=_gain_db(actual, oracle),
    )
    return result


@torch.inference_mode()
def measure_deep(model_name, sample, block):
    sr, ref, base = sample.pred.image, sample.ref, sample.base
    missing, residual, error = ref - base, sr - base, sr - ref
    row = dict(
        base_rmse=rms(missing),
        sr_rmse=rms(error),
        **_alignment("residual", residual, missing),
        residual_correlation=_cosine(residual, missing, centered=True),
    )
    budget = error_budget(error, sample.op) if not sample.raw and row["sr_rmse"] else None
    for name in ("base", "u", "v", "corner"):
        key = "q" if name == "corner" else name + "_fraction"
        fraction = budget[key] if budget else None
        row[name + "_error_fraction"] = fraction
        row[name + "_ceiling_db"] = ceiling_db(fraction) if fraction is not None else None
    if model_name in DEEP_PROBES:
        extra = DEEP_PROBES[model_name](sample, block)
        if row.keys() & extra.keys():
            raise ValueError("Deep diagnostics overwrite shared metrics")
        row.update(extra)
    return row


class DeepValidationProbes(ValidationProbes):
    folder = "deep_probes"

    def metrics(self, sample):
        return measure_deep(self.model_name, sample, self.options.oracle_block)
