"""Volume metrics on a fixed unit dynamic range and patient-level summaries."""

import math
from collections import defaultdict
from statistics import fmean, median

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .operators import Sampling


def psnr(error: Tensor) -> float:
    mse = error.double().square().mean().item()
    return -10 * math.log10(mse) if mse else math.inf


def ssim(pred: Tensor, ref: Tensor) -> float:
    """Mean slice SSIM, Gaussian 11x11, sigma 1.5, population moments, valid centers."""
    if min(ref.shape[-2:]) < 11:
        raise ValueError("SSIM requires at least 11 rows and columns")
    axis = torch.arange(-5, 6, device=ref.device, dtype=ref.dtype)
    kernel = torch.softmax(-0.5 * (axis / 1.5).square(), 0)
    window = torch.outer(kernel, kernel)[None, None]
    scores = []
    # Bound convolution workspace independently of volume size.
    for x, y in zip(pred.split(8), ref.split(8)):
        stats = torch.cat([x, y, x * x, y * y, x * y])
        mx, my, xx, yy, xy = F.conv2d(stats, window).chunk(5)
        luminance = (2 * mx * my + 0.01**2) / (mx.square() + my.square() + 0.01**2)
        contrast = (2 * (xy - mx * my) + 0.03**2) / (xx + yy - mx.square() - my.square() + 0.03**2)
        scores.append((luminance * contrast).mean(dim=(1, 2, 3)))
    return torch.cat(scores).mean().item()


def score(pred: Tensor, ref: Tensor, op: Sampling) -> dict[str, float]:
    """Compute norms over a complete sequence, never averaging slice NRMSEs."""
    if pred.shape != ref.shape or not torch.isfinite(pred).all():
        raise ValueError("Invalid prediction shape or non-finite values")
    fg = ref.abs() > 0.05 * ref.abs().amax()
    if not fg.any():
        raise ValueError("Empty foreground in reference volume")
    error = pred - ref
    result = {
        "fg_nrmse": (error[fg].norm() / ref[fg].norm()).item(),
        "psnr_db": psnr(error),
        "fg_psnr_db": psnr(error[fg]),
        "ssim": ssim(pred, ref),
    }
    if op.family != "M":
        result["corner_rmse"] = op.corner(error).square().mean().sqrt().item()
        result["known_rmse"] = op.base(error).square().mean().sqrt().item()
    return result


def summarize(rows: list[dict]) -> dict:
    """Average sequences within patient, then give each patient equal weight."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["subject"]].append(row)

    def average(items):
        # Mixed image/RSS cohorts have no shared linear error decomposition.
        return {
            key: fmean(row[key] for row in items)
            for key in items[0]
            if all(key in row for row in items)
        }

    patients = {}
    for subject, scans in grouped.items():
        values = average([scan["metrics"] for scan in scans])
        if "seconds" in scans[0]:
            values["seconds"] = sum(scan["seconds"] for scan in scans)
        patients[subject] = values
    overall = average(list(patients.values()))
    if "seconds" in overall:
        overall["median_seconds"] = median(p["seconds"] for p in patients.values())
    return {"mean": overall, "patients": patients, "sequences": rows}


def paired_nrmse(reference: dict, candidate: dict, seed: int) -> dict:
    """Paired patient bootstrap for the prespecified primary endpoint only."""

    def key(report):
        scans = sorted(
            (
                s["subject"],
                s["modality"],
                s["reference_id"],
                s.get("observation_id"),
                s["grid"]["spacing_xy"],
                s["grid"]["shape_shw"],
            )
            for s in report["sequences"]
        )
        return report["split"], report["sampling"], scans

    if any(r.get("action") != "eval" for r in (reference, candidate)):
        raise ValueError("Only formal eval reports can be compared")
    if key(reference) != key(candidate):
        raise ValueError("Reports have different reference data, splits or degradation")
    a, b = reference["patients"], candidate["patients"]
    if a.keys() != b.keys() or not a:
        raise ValueError("Patient sets must match")
    pairs = {}
    for subject in sorted(a):
        old, new = a[subject]["fg_nrmse"], b[subject]["fg_nrmse"]
        pairs[subject] = {"reference": old, "candidate": new, "delta": new - old}
    deltas = np.array([row["delta"] for row in pairs.values()])
    ci = None
    if len(deltas) > 1:
        rng = np.random.default_rng(seed)
        draws = [rng.choice(deltas, size=(100, len(deltas))).mean(1) for _ in range(20)]
        ci = np.quantile(np.concatenate(draws), [0.025, 0.975]).tolist()
    stats = {
        "patients": len(pairs),
        "mean_delta": float(deltas.mean()),
        "ci95": ci,
        "improved": int((deltas < 0).sum()),
        "worse": int((deltas > 0).sum()),
        "tied": int((deltas == 0).sum()),
        "worst_delta": float(deltas.max()),
    }
    return {
        "metric": "fg_nrmse",
        "delta": "candidate - reference",
        "seed": seed,
        "sampling": reference["sampling"],
        "split": reference["split"],
        "summary": stats,
        "patients": pairs,
    }
