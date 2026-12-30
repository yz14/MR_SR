"""Collect only selected views. Never put source images in a training checkpoint."""

import hashlib
import json
import pickle
import random
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from ..input_preview import Pair, PairSampler
from ..operators import Sampling
from ..paths import local_path
from .gallery import write_gallery

if TYPE_CHECKING:
    from ..config.settings import PredictionPreview
    from ..training import TrainConfig


class ValidationReservoir:
    """A reproducible reservoir over slices of the normal validation pass."""

    def __init__(self, count, seed, epoch):
        self.count = count
        self.random = random.Random(f"val-preview-{seed}-{epoch}")
        self.seen = 0
        self.items = []

    def selected(self, size):
        """Yield only selected rows. Append/replace each item before advancing."""
        for row in range(size):
            self.seen += 1
            slot = (
                len(self.items)
                if self.seen <= self.count
                else self.random.randrange(self.seen)
            )
            if slot < self.count:
                yield row, slot

    def put(self, slot, item):
        if slot == len(self.items):
            self.items.append(item)
        else:
            self.items[slot] = item


class ValidationSamples(ValidationReservoir):
    def capture(self, index, volume, op, start, base, output, scale):
        for row, slot in self.selected(len(base)):
            pixels = torch.stack(
                (
                    base[row, 0].detach().float().cpu(),
                    volume.images[start + row, 0] / scale,
                )
            )
            h, w = pixels.shape[-2:]
            info = dict(
                case_number=index,
                slice=volume.metadata["slice_start"] + start + row,
                source="kspace" if volume.kspace is not None else "image",
                family=op.family,
                scale_xy=[op.sx, op.sy],
                task="xy",
                spacing_xy=list(volume.spacing),
                geometry=[],
                crop_xy=None,
                cutoff=op.cutoff if op.family == "F" else None,
                input_hw=[h, w],
                lr_hw=[h // op.sy, w // op.sx],
                normalization=float(scale),
                noise_sigma=0.0,
                noise_relative=0.0,
                display_range=[
                    min(0.0, float(pixels.min())),
                    max(0.0, float(pixels.max())),
                ],
            )
            # output is the normalized prediction, before predict() restores intensity.
            item = (Pair(pixels, info), output[row, 0].detach().float().clone())
            self.put(slot, item)


@contextmanager
def isolated_rng(device):
    """Keep diagnostic calculations out of all training random streams."""
    py, np_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        try:
            yield
        finally:
            random.setstate(py)
            np.random.set_state(np_state)


@contextmanager
def isolated_inference(model):
    """Extra inference must not advance RNGs or leave a different module mode."""
    device = next(model.parameters()).device
    modes = [(m, m.training) for m in model.modules()]
    with isolated_rng(device), torch.inference_mode():
        buffers = [(b, b.clone()) for b in model.buffers()]
        try:
            model.eval()
            yield device
        finally:
            for b, old in buffers:
                b.copy_(old)
            for m, training in modes:
                m.training = training


def training_predictions(model, pairs):
    result = []
    with isolated_inference(model) as device:
        for pair in pairs:
            info = pair.info
            op = Sampling(
                info["family"], *info["scale_xy"], cutoff=info["cutoff"] or 1.0
            )
            base = pair.pixels[0][None, None].to(device, copy=True)
            pred = model(base, op, tuple(info["spacing_xy"])).image
            if pred.shape != base.shape or not torch.isfinite(pred).all():
                raise FloatingPointError("Invalid train preview prediction")
            result.append((pair, pred[0, 0].detach().float().cpu().clone()))
    return result


class PredictionMonitor:
    def __init__(
        self,
        output: Path,
        options: "PredictionPreview",
        train: "TrainConfig",
        signature: dict,
        checkpoint: Path | None,
        first_epoch: int,
    ):
        self.root = output / "debug" / "predictions"
        self.root.mkdir(parents=True, exist_ok=True)
        self.options = options
        self.train = train
        self.first = first_epoch
        self.pairs = []
        self.source_epoch = None
        self.cache = "train_samples.pt"
        self.key = hashlib.sha256(
            json.dumps([signature, options.train_samples], sort_keys=True).encode()
        ).hexdigest()
        if checkpoint and options.fixed_samples and options.train_samples:
            self._restore(
                local_path(checkpoint.parent / "debug" / "predictions" / self.cache)
            )
        print("Prediction previews:", self.root, flush=True)

    def _restore(self, path):
        # This is an optional local sidecar, not part of resume compatibility.
        try:
            with path.open("rb") as stream:
                data = torch.load(stream, weights_only=True, map_location="cpu")
            if data["key"] != self.key or not 1 <= data["epoch"] < self.first:
                raise ValueError("incompatible preview")
            pairs = [Pair(pixels, info) for pixels, info in data["pairs"]]
            if not 0 < len(pairs) <= self.options.train_samples:
                raise ValueError("invalid sample count")
            for pair in pairs:
                if (
                    list(pair.pixels.shape) != [2, *pair.info["input_hw"]]
                    or not torch.isfinite(pair.pixels).all()
                ):
                    raise ValueError("invalid sample")
        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            EOFError,
            pickle.UnpicklingError,
        ):
            print(
                "Preview cache absent or incompatible. Sampling new training pairs on resume.",
                flush=True,
            )
            return
        self.pairs, self.source_epoch = pairs, data["epoch"]
        self._save()

    def _save(self):
        path = self.root / self.cache
        temp = path.with_suffix(".pt.tmp")
        with temp.open("wb") as stream:
            torch.save(
                {
                    "key": self.key,
                    "epoch": self.source_epoch,
                    "pairs": [(p.pixels, p.info) for p in self.pairs],
                },
                stream,
            )
        temp.replace(path)

    def start(self, epoch, preview=None):
        cfg = self.options
        self.epoch = epoch
        self.due = (
            epoch in (self.first, self.train.epochs) or epoch % cfg.interval_epochs == 0
        )
        self.sampler = None
        self.validation = None
        if self.due:
            if cfg.train_samples and (not cfg.fixed_samples or not self.pairs):
                if preview is not None and preview.count == cfg.train_samples:
                    self.sampler = preview
                else:
                    self.sampler = PairSampler(
                        cfg.train_samples, self.train.seed, epoch, self.train.dual_only
                    )
            if cfg.val_samples:
                self.validation = ValidationSamples(
                    cfg.val_samples, self.train.seed, 0 if cfg.fixed_samples else epoch
                )

    def finish(self, model):
        if not self.due:
            return
        if self.sampler is not None:
            self.pairs = self.sampler.pairs
            self.source_epoch = self.epoch
            if self.options.fixed_samples:
                self._save()
        groups = {}
        if self.pairs:
            groups["train"] = training_predictions(model, self.pairs)
        if self.validation is not None:
            groups["val"] = self.validation.items
        write_gallery(self.root, self.epoch, self.source_epoch, groups, self.options)
        self.validation = self.sampler = None
