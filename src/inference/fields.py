"""IP-001 calibration fields in LR volume-peak units. All operations are per scan."""

import torch
import torch.nn.functional as F
from torch import Tensor

from ..operators import Sampling


def adjacent(x: Tensor) -> Tensor:
    """One [1, 2, 1]/4 pass along slices with replicated end slices."""
    return (torch.cat((x[:1], x[:-1])) + 2 * x + torch.cat((x[1:], x[-1:]))) / 4


def _step(x: Tensor, lo: float, hi: float) -> Tensor:
    t = ((x - lo) / (hi - lo)).clamp(0, 1)
    return t.square() * (3 - 2 * t)


def local_mean(x: Tensor) -> Tensor:
    return F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)


def _legacy_risk(x, positive, mu):
    spread = (local_mean(x.square()) - mu.square()).clamp_min(0).sqrt()
    gx, gy = torch.gradient(x, dim=(2, 3))
    grad = local_mean((gx.square() + gy.square()).sqrt())
    prev = torch.cat((mu[:1], mu[:-1]))
    following = torch.cat((mu[1:], mu[-1:]))
    change = ((mu - prev).abs() + (mu - following).abs()) * 0.5
    quiet = 1 - _step(0.5 * (spread + grad), 0.006, 0.022)
    stable = 1 - _step(change, 0.003, 0.018)
    ratio = positive / (mu.clamp_min(0) + 0.005)
    return (
        (1 - _step(mu, 0.025, 0.045))
        * (0.25 + 0.75 * _step(ratio, 0.30, 0.78))
        * (0.5 + 0.5 * quiet)
        * (0.5 + 0.5 * stable)
    )


def _risk(x, field, mu, prior):
    patches = F.pad(x, (2, 2, 2, 2), mode="replicate").unfold(2, 5, 1).unfold(3, 5, 1)
    center = x[..., None, None]
    rank = (patches < center).double().mean((-2, -1))
    rank += 0.5 * (patches == center).double().mean((-2, -1))
    avg = adjacent(field)
    post = prior + avg
    local = _step(post - local_mean(post), -0.005, 0.020)
    rise = _step(post, 0.035, 0.080)
    boost = _step(avg, 0.010, 0.030)
    stable = 1 - _step((field - avg).abs(), 0.0005, 0.004)
    score = (0.40 * local + 0.20 * rank + 0.20 * rise + 0.20 * boost) * (
        0.8 + 0.2 * stable
    )
    return score * (1 - _step(mu, 0.03, 0.055))


def _match_budget(full: Tensor, risk: Tensor, target: Tensor) -> Tensor:
    """Match the new risk map's actual mass using the legacy spatial distribution."""
    shape = full * (0.02 + 0.98 * risk.square())
    lo, hi = full.new_zeros(()), full.new_tensor(51.0)
    for _ in range(39):
        mid = (lo + hi) * 0.5
        below = torch.minimum(full, shape * mid).sum() < target
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    return torch.where(target > 0, torch.minimum(full, shape * hi), 0.0)


def b6_5(x: Tensor, field: Tensor, mu: Tensor, prior: Tensor, op: Sampling) -> Tensor:
    positive = field.clamp_min(0)
    full = positive - positive * (0.5 + 0.5 * _step(mu, 0.02, 0.10))
    new = full * _step(_risk(x, field, mu, prior), 0.60, 0.85) * (mu <= 0.05)
    new = new * (0.125 * full.sum() / new.sum().clamp_min(1e-20)).clamp_max(1.0)
    old = _match_budget(full, _legacy_risk(x, positive, mu), new.sum())
    p, q = op.base(torch.cat((new, old))).chunk(2)
    return adjacent(field) - (0.75 * (0.5 * p + 0.5 * adjacent(p)) + 0.25 * adjacent(q))


def window_drop(field: Tensor, mu: Tensor, op: Sampling, *, d100: bool) -> Tensor:
    """The window is applied to the original positive field before projection."""
    dual = op.sx == op.sy == 2
    gate = adjacent(1 - _step(mu, 0.020, 0.030 if dual else 0.035))
    p = field.clamp_min(0)
    delta = adjacent(op.base(gate * (12 * p.square() / (1 + 12 * p))))
    if not (dual and d100):
        return delta
    smooth = adjacent(adjacent(delta))
    return smooth + (
        delta.mean((-2, -1), keepdim=True) - smooth.mean((-2, -1), keepdim=True)
    )
