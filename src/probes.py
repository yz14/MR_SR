"""Predefined synthetic structures for measuring geometric errors, never patient scores."""

import math

import numpy as np
import torch
from torch import nn

from .evaluation import predict
from .operators import Sampling


def edge_profile(profile: np.ndarray, distances: np.ndarray, mm: float) -> dict:
    """Nearest upward crossings relative to the known step from 0 to 1."""

    def crossing(level):
        left = np.where((profile[:-1] < level) & (profile[1:] >= level))[0]
        if not left.size:
            return None
        k = left[np.argmin(abs(distances[left]))]
        return float(np.interp(level, profile[k : k + 2], distances[k : k + 2])) * mm

    lo, hi = crossing(0.1), crossing(0.9)
    return {
        "width_10_90_mm": hi - lo if lo is not None and hi is not None else None,
        "midpoint_mm": crossing(0.5),
        "overshoot": max(0.0, float(profile.max() - 1)),
        "undershoot": max(0.0, float(-profile.min())),
    }


def line_pairs(profile: np.ndarray, centers: list[int], tolerance: float = 1.0) -> dict:
    """One distinct above-half-contrast run per expected line, in the central ROI."""
    segments = np.diff(np.pad((profile >= 0.5).astype(int), 1))
    runs = list(zip(np.where(segments == 1)[0], np.where(segments == -1)[0]))
    detected = set()
    merged = 0
    for start, stop in runs:
        if sum(start <= c < stop for c in centers) > 1:
            merged += 1
            continue
        midpoint = (start + stop - 1) / 2
        closest = min(centers, key=lambda c: abs(midpoint - c))
        if abs(closest - midpoint) <= tolerance:
            detected.add(closest)
    pairs = len(centers) // 2
    hits = sum(a in detected and b in detected for a, b in zip(centers[::2], centers[1::2]))
    return {
        "pair_detection_rate": hits / pairs,
        "missed_lines": len(centers) - len(detected),
        "extra_runs": len(runs) - len(detected) - merged,
        "merged_runs": merged,
    }


def probe(model: nn.Module | None, op: Sampling, mm: float, hard: bool) -> dict:
    """Add all structures before degrading. Coordinates are known exactly."""
    if mm <= 0:
        raise ValueError("Positive pixel spacing required")
    size = 96
    y, x = torch.meshgrid(torch.arange(size) - 48, torch.arange(size) - 48, indexing="ij")
    # Distance bins spaced 1/sqrt(17) pixel for a 1:4 slanted edge.
    bins = 4 * x - y
    step = (bins >= 0).float()
    corner = ((x >= 0) & (y >= 0)).float()
    diagonal = ((x - y).abs() <= 1).float()
    centers = [12, 14, 28, 31, 44, 48, 60, 66, 76, 84]
    bright = torch.zeros_like(step)
    bright[:, centers] = 1.0
    ref = torch.stack((step, corner, diagonal, bright, 1 - bright))[:, None]
    # Scale each phantom independently, as for five separate cases.
    output = torch.cat(
        [predict(model, op.degrade(image), op, (mm, mm), 1, hard=hard) for image in ref.split(1)]
    )
    levels = np.arange(-40, 41)
    profile = np.array(
        [output[0, 0][(bins == int(level)) & (y.abs() < 30)].mean().item() for level in levels]
    )
    error = output - ref
    roi = error[:, 0, 36:60, 36:60]
    lines = output[3:, 0, 16:-16].mean(dim=1).numpy()
    return {
        "slanted_edge": edge_profile(profile, (levels + 0.5) / math.sqrt(17), mm),
        "corner_rmse": roi[1].square().mean().sqrt().item(),
        "diagonal_rmse": roi[2].square().mean().sqrt().item(),
        "bright": line_pairs(lines[0], centers),
        "dark": line_pairs(1 - lines[1], centers),
    }
