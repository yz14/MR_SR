"""The IP-001 volume policy wraps inference only. Inputs are ordered, uncut LR scans."""

import torch
from torch import Tensor

from ..models.ip001 import Relay
from ..operators import Sampling
from .fields import adjacent, b6_5, local_mean, window_drop
from .options import Inference
from .smooth import FrozenSmooth


def validate_scan(shape, op: Sampling):
    if (
        op.family != "F"
        or op.cutoff != 1
        or (op.sx, op.sy) not in {(2, 2), (2, 1), (1, 2)}
        or tuple(shape) != (18, 256, 256)
    ):
        raise ValueError(
            "IP-001 inference needs 18 ordered 256x256 slices, F x2 and full cutoff"
        )


def s6_profile(low: Tensor) -> tuple[Tensor, Tensor]:
    peaks = low.abs().amax((1, 2, 3), keepdim=True).clamp_min(1e-8)
    blend = adjacent(low.new_tensor([0.0] * 4 + [1.0] * 14))[:, None, None, None]
    scales = torch.lerp(peaks.amax().expand_as(peaks), adjacent(peaks), blend)
    gains = torch.tensor(
        [0.25] * 4 + [0.75] * 4 + [1.0] * 2 + [0.75] * 4 + [0.5] * 4,
        dtype=torch.float64,
    )
    return scales, adjacent(gains)[:, None, None, None]


class IP001Policy:
    def __init__(self, options: Inference, device):
        self.options = options
        self.head = (
            FrozenSmooth(options.smooth_checkpoint, options.smooth_sha256, device)
            if options.smooth
            else None
        )

    @torch.inference_mode()
    def predict(
        self, model, low, op, spacing, batch_size, *, hard, capture, probe, lifted
    ):
        if not hard or not isinstance(model, Relay) or model.fusion != "mean":
            raise ValueError(
                "IP-001 inference requires the mean relay and hard projection"
            )
        validate_scan((len(low), low.size(-2) * op.sy, low.size(-1) * op.sx), op)
        device = next(model.parameters()).device
        low = low.cpu().float()
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        peak = low.abs().amax().clamp_min(1e-8)
        normalized = low / peak
        if self.options.s6:
            scales, gain = s6_profile(low)
            gain = gain.to(device)
        else:
            scales, gain = peak.expand(len(low), 1, 1, 1), 1.0

        bases, images = [], []
        for start in range(0, len(low), batch_size):
            sl = slice(start, start + batch_size)
            base = op.lift(normalized[sl].to(device))
            x = op.lift((low[sl] / scales[sl]).to(device)) if self.options.s6 else base
            pred = model(x, op, spacing, hard=True)
            if probe is not None:
                # The probe sees the raw model and its actual normalization.
                probe(start, x, pred, scales[sl])
            bases.append(base)
            images.append(pred.image)
        base = torch.cat(bases)
        physical = base * peak.to(device)
        prediction = torch.cat(images) * scales.to(device)
        result = prediction.double()
        if self.options.s6:
            result = physical.double() + gain * (result - physical.double())
        if self.head is not None:
            # Preserve the frozen head's FP32 unit conversion before FP64 projection.
            unit = peak.to(device)
            field = (self.head(normalized, op) * unit).double() / unit.double()
            x = physical.double() / unit.double()
            prior = prediction.double() / unit.double()
            if self.options.s6:
                prior = x + gain * (prior - x)
            mu = local_mean(x)
            correction = b6_5(x, field, mu, prior, op) if self.options.b6_5 else field
            if self.options.directional_windows:
                correction = correction - window_drop(
                    field, mu, op, d100=self.options.d100
                )
            result = result + correction * unit.double()
        output = result.float().cpu()
        if not torch.isfinite(output).all():
            raise ValueError("Non-finite IP-001 inference output")
        if lifted is not None:
            lifted.copy_(base)
        if capture is not None:
            for start in range(0, len(low), batch_size):
                sl = slice(start, start + batch_size)
                capture(start, base[sl], output[sl] / peak, peak)
        return output
