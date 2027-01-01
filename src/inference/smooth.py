"""Frozen P1-B smooth head, full-data fold 0. No module initialization or RNG."""

import hashlib
import io
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from ..operators import Sampling


def _basis(size: int, shift: float) -> Tensor:
    axis = (torch.arange(size, dtype=torch.float64) + shift) / size
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    indices = [
        (v, u)
        for v in range(9)
        for u in range(-8, 9)
        if (v or u > 0) and u * u + v * v <= 64
    ]
    k = torch.tensor(indices, dtype=torch.float64)
    phase = 2 * math.pi * (k[:, :1] * y.flatten() + k[:, 1:] * x.flatten())
    return torch.cat((phase.cos(), phase.sin())).float()


def _features(lr: Tensor, op: Sampling) -> tuple[Tensor, Tensor]:
    # CPU statistics and FFT follow the calibration path, even for CUDA inference.
    v = lr.flatten(1)
    quantiles = torch.quantile(v, lr.new_tensor([0.1, 0.5, 0.9]), dim=1).T
    shape = lr.new_tensor([op.sx - 1, op.sy - 1]).expand(len(lr), -1)
    g = torch.cat(
        (
            v.mean(1, keepdim=True) * 3,
            v.std(1, correction=0, keepdim=True) * 4,
            quantiles * 2,
            shape,
        ),
        1,
    )
    base = op.lift(lr)
    mean = F.avg_pool2d(base, 8)
    sigma = (F.avg_pool2d(base.square(), 8) - mean.square()).clamp_min(0).sqrt()
    gx = F.avg_pool2d((base - base.roll(1, 3)).abs(), 8)
    gy = F.avg_pool2d((base - base.roll(1, 2)).abs(), 8)
    local = (
        torch.cat((3 * mean, 10 * sigma, 15 * gx, 15 * gy), 1)
        .flatten(2)
        .transpose(1, 2)
    )
    return g, torch.cat((local, g[:, None].expand(-1, 1024, -1)), 2)


def _weights(blob: dict, device) -> dict[str, Tensor]:
    if not isinstance(blob, dict) or not isinstance(blob.get("signature"), dict):
        raise ValueError("Missing P1-B smooth checkpoint signature")
    signature = blob.get("signature", {})
    if (
        signature.get("kind") != "smooth"
        or signature.get("stage") != 2000
        or blob.get("step") != 2000
    ):
        raise ValueError("Expected P1-B smooth step 2000")
    net = blob.get("net", {})
    shapes = {
        f"{name}.{key}": (7, *shape)
        for name, width in (("global_dc", 7), ("local", 11))
        for key, shape in zip("abcd", [(width, 16), (1, 16), (16, 1), (1, 1)])
    }
    if not isinstance(net, dict) or set(net) != set(shapes):
        raise ValueError("Unexpected smooth state keys")
    result = {}
    for name, shape in shapes.items():
        t = net[name]
        if (
            not isinstance(t, Tensor)
            or t.dtype != torch.float32
            or t.shape != shape
            or not torch.isfinite(t).all()
        ):
            raise ValueError(f"Invalid smooth tensor {name}")
        result[name] = t[:1].detach().to(device, copy=True)
    return result


class FrozenSmooth:
    def __init__(self, path: str, sha256: str, device):
        data = Path(path).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError("smooth_checkpoint SHA-256 mismatch")
        blob = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        self.weights = _weights(blob, device)
        # Local fields are projected onto a radius-8 circular passband without DC.
        self.encode = _basis(32, 3.5 / 8).T.contiguous().to(device) * (2 / 1024)
        self.decode = _basis(256, 0).to(device)

    def _dense(self, name: str, inputs: Tensor) -> Tensor:
        a, b, c, d = (self.weights[f"{name}.{key}"] for key in "abcd")
        hidden = torch.tanh(torch.bmm(inputs.to(a.device), a) + b)
        return (torch.bmm(hidden, c) + d).squeeze(-1)

    @torch.inference_mode()
    def __call__(self, normalized_lr: Tensor, op: Sampling) -> Tensor:
        g, local = _features(normalized_lr, op)
        dc = (
            0.05 * torch.tanh(self._dense("global_dc", g[None]))[0, :, None, None, None]
        )
        y = torch.tanh(self._dense("local", local.reshape(1, -1, 11))).reshape(-1, 1024)
        z = ((y - y.mean(1, keepdim=True)) @ self.encode) @ self.decode
        z = z.reshape(len(g), 1, 256, 256)
        cap = (0.05 - dc.abs()).clamp_max(0.025)
        peak = z.abs().amax((-2, -1), keepdim=True).clamp_min(1.0)
        return dc + z * (cap / peak)
