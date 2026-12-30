"""Development-only IP-001 diagnostics. None of these functions are used for inference."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from .metrics import psnr
from .models.common import Prediction
from .operators import Sampling


def ceiling_db(q: float) -> float:
    if not 0 <= q <= 1:
        raise ValueError("Expected an energy fraction in [0,1]")
    return -10 * math.log10(1 - q) if q < 1 else math.inf


def error_budget(error: Tensor, op: Sampling) -> dict[str, float]:
    if op.family == "M":
        raise ValueError("The orthogonal bound requires a linear sampling operator")
    error = error.double()
    total = error.square().sum().item()
    ratios = [
        min(1.0, band.square().sum().item() / total) if total else 0.0 for band in op.bands(error)
    ]
    return dict(
        base_fraction=ratios[0],
        u_fraction=ratios[1],
        v_fraction=ratios[2],
        q=ratios[3],
        ceiling_db=ceiling_db(ratios[3]),
    )


def oracle_corner(
    c1: Tensor, c2: Tensor, truth: Tensor, op: Sampling, block: int
) -> tuple[Tensor, Tensor]:
    """Choose by block corner MSE, including partial edge blocks. Reproject once."""
    if block < 1:
        raise ValueError("Block size must be positive")
    difference = (c1 - truth).square() - (c2 - truth).square()
    wins = F.avg_pool2d(difference, block, stride=block, ceil_mode=True) <= 0
    mask = wins.repeat_interleave(block, -2).repeat_interleave(block, -1)
    chosen = torch.where(mask[..., : c1.size(-2), : c1.size(-1)], c1, c2)
    return op.corner(chosen), wins


def diagnose(
    baseline: Tensor, prediction: Prediction, ref: Tensor, op: Sampling, block: int
) -> dict[str, float]:
    c1, c2 = prediction.c1, prediction.c2
    if c1 is None or c2 is None:
        raise ValueError("A dual-order prediction is required")
    metrics = error_budget(baseline - ref, op)
    chosen, wins = oracle_corner(c1, c2, op.corner(ref), op, block)
    context = prediction.image - prediction.corner
    for name, image in {
        "baseline": baseline,
        "xy": context + c1,
        "yx": context + c2,
        "equal": context + (c1 + c2) / 2,
        "oracle": context + chosen,
        "relay": prediction.image,
    }.items():
        metrics[f"{name}_psnr_db"] = psnr(image - ref)
    metrics["xy_block_fraction"] = wins.float().mean().item()
    return metrics
