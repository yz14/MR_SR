"""Atomic, epoch-boundary training snapshots. best.pt keeps its inference format."""

import hashlib
import json
import pickle
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from .optimization import UpdatePolicy


@dataclass(frozen=True)
class CheckpointPolicy:
    save_best: bool = True
    save_last: bool = False
    save_interval: int | None = None
    resume_from: Path | None = None

    @property
    def full(self):
        return (
            self.save_last
            or self.save_interval is not None
            or self.resume_from is not None
        )


def data_signature(cases) -> str:
    """Bind RNG-driven case ordering to selected sources without storing patient paths."""
    digest = hashlib.sha256()
    for case in cases:
        row = [case.split, case.subject, case.dataset, case.modality, case.format]
        for path in (case.path, case.seg_path, case.kspace_path):
            if path is None:
                continue
            files = [path]
            if path.is_dir():
                files = sorted(p for p in path.iterdir() if p.is_file())
            elif case.format == "analyze" and path.suffix.lower() in {".hdr", ".img"}:
                files.append(
                    path.with_suffix(
                        ".img" if path.suffix.lower() == ".hdr" else ".hdr"
                    )
                )
            for source in files:
                stat = source.stat()
                row.append((str(source.resolve()), stat.st_size, stat.st_mtime_ns))
        digest.update(json.dumps(row).encode())
    return digest.hexdigest()


def _save(path: Path, value: dict) -> None:
    temp = path.with_suffix(".pt.tmp")
    try:
        with temp.open("wb") as stream:
            torch.save(value, stream)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _random_states(rng, device):
    # Convert NumPy's uint32 array to primitives for weights_only=True.
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return {
        "training": rng.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), pos, has_gauss, cached),
    }


@dataclass
class TrainingState:
    model: torch.nn.Module
    rng: torch.Generator
    details: dict
    optimizer: torch.optim.Optimizer
    scheduler: object
    update: UpdatePolicy
    signature: dict
    history: list = field(default_factory=list)
    best_weights: dict | None = None
    best_report: dict | None = None

    @classmethod
    def create(cls, model, rng, details, options, policy, train, val):
        optimizer, scheduler, update = options.build(model, details["train"]["lr"])
        signature = {}
        if policy.full:
            signature = {
                "model": details["model"],
                "sampling": details["sampling"],
                "train": {k: v for k, v in details["train"].items() if k != "epochs"},
                "optimization": asdict(options),
                "data": data_signature([*train, *val]),
                "device": str(update.device),
                "threads": torch.get_num_threads(),
            }
            if "mode" in details:
                signature["mode"] = details["mode"]
            if "inference" in details:
                # A relocated identical head is safe. Its content hash is part of the policy.
                signature["inference"] = {
                    k: v for k, v in details["inference"].items() if k != "smooth_checkpoint"
                }
        state = cls(model, rng, details, optimizer, scheduler, update, signature)
        if policy.resume_from:
            state.resume(policy.resume_from)
        return state

    def resume(self, path: Path):
        try:
            with path.open("rb") as stream:
                saved = torch.load(stream, map_location="cpu", weights_only=True)
        except (EOFError, pickle.UnpicklingError, RuntimeError) as exc:
            raise ValueError(
                "Cannot read checkpoint.resume_from as a training snapshot"
            ) from exc
        if not isinstance(saved, dict) or saved.get("training_version") != 1:
            raise ValueError(
                "resume_from requires last.pt or an epoch checkpoint, not best.pt"
            )
        required = {
            "signature",
            "epoch",
            "details",
            "history",
            "state_dict",
            "optimizer",
            "scheduler",
            "scaler",
            "best_weights",
            "best_report",
            "rng",
        }
        if not required.issubset(saved):
            raise ValueError("Incomplete checkpoint.resume_from")
        mode = self.signature.get("mode", "train")
        previous = saved["signature"].get("mode", "train")
        if previous != mode:
            raise ValueError(f"Incompatible resume_from mode: {previous} -> {mode}")
        if saved["signature"].get("inference") != self.signature.get("inference"):
            raise ValueError("Incompatible resume_from inference")
        for key, value in self.signature.items():
            if saved["signature"].get(key) != value:
                raise ValueError(f"Incompatible resume_from {key}")
        completed = saved["epoch"]
        if completed >= self.details["train"]["epochs"]:
            if mode == "overfit":
                raise ValueError(f"overfit.steps must exceed resumed step {completed}")
            raise ValueError(f"training.epochs must exceed resumed epoch {completed}")
        self.history = saved["history"]
        if (
            completed < 1
            or len(self.history) != completed
            or self.history[-1]["epoch"] != completed
        ):
            raise ValueError("Invalid checkpoint epoch history")
        self.model.load_state_dict(saved["state_dict"])
        self.optimizer.load_state_dict(saved["optimizer"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(saved["scheduler"])
        if self.update.scaler is not None:
            self.update.scaler.load_state_dict(saved["scaler"])
        self.best_weights = saved["best_weights"]
        self.best_report = saved["best_report"]
        for key in ("best_epoch", "parent", "initial_metrics"):
            if key in saved["details"]:
                self.details[key] = saved["details"][key]
        self.details["resumed_epoch"] = completed
        states = saved["rng"]
        self.rng.set_state(states["training"])
        torch.set_rng_state(states["torch"])
        if states["cuda"] is not None:
            torch.cuda.set_rng_state(states["cuda"], self.update.device)
        random.setstate(states["python"])
        np.random.set_state(states["numpy"])

    def record_best(self, epoch: int, report: dict):
        self.details["best_epoch"] = epoch
        self.best_report = report
        # The resumed run gets its own best.pt even if every new epoch is worse.
        self.best_weights = {
            k: v.detach().to("cpu", copy=True)
            for k, v in self.model.state_dict().items()
        }

    def export_best(self, output: Path):
        _save(
            output / "best.pt",
            {"details": self.details, "state_dict": self.best_weights},
        )

    def finish_epoch(self, epoch: int, output: Path, policy: CheckpointPolicy):
        score = self.history[-1]["val"]["fg_nrmse"]
        self.advance(epoch, output, policy, score)

    def advance(self, epoch: int, output: Path, policy: CheckpointPolicy, score: float):
        """Advance the schedule and save a completed optimization boundary."""
        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step(score)
        elif self.scheduler is not None:
            self.scheduler.step()
        periodic = policy.save_interval and epoch % policy.save_interval == 0
        if not (policy.save_last or periodic):
            return
        snapshot = {
            "training_version": 1,
            "epoch": epoch,
            "signature": self.signature,
            "details": self.details,
            "state_dict": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict()
            if self.scheduler is not None
            else None,
            "scaler": self.update.scaler.state_dict()
            if self.update.scaler is not None
            else None,
            "rng": _random_states(self.rng, self.update.device),
            "history": self.history,
            "best_weights": self.best_weights,
            "best_report": self.best_report,
        }
        if policy.save_last:
            _save(output / "last.pt", snapshot)
        if periodic:
            _save(output / f"epoch_{epoch:04d}.pt", snapshot)
