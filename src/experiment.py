"""Run bookkeeping and checkpoint selection. Only development NRMSE selects weights."""

import json
import math
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from .data.volumes import Case, select
from .evaluation import evaluate, patient_key
from .models import build_model
from .operators import Sampling
from .training import TrainConfig, initialize_adaptive, train_epoch


def _json_ready(value):
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            raise ValueError("NaN in experiment results")
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_ready(item) for item in value]
    return value


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_ready(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def restore(path: Path, device: str) -> tuple[nn.Module, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    details = checkpoint["details"]
    model = build_model(**details["model"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), details


def cohort(cases: list[Case]) -> list[str]:
    return sorted({patient_key(case.subject) for case in cases})


def check_holdout(details: dict, cases: list[Case]) -> None:
    train = set(details["train_patients"])
    val = set(details["val_patients"])
    for case in cases:
        key = patient_key(case.subject)
        if key in train or (case.split != "val" and key in val):
            raise ValueError("Evaluation cohort overlaps training or model selection")


def prepare_training(
    cases: list[Case],
    op: Sampling,
    model_spec: dict,
    config: TrainConfig,
    device: str,
    init: Path | None = None,
) -> tuple[list[Case], list[Case], nn.Module, torch.Generator, dict]:
    """Shared initialization for training and a write-free preflight."""
    train, val = select(cases, "train"), select(cases, "val")
    if set(cohort(train)) & set(cohort(val)):
        raise ValueError("Subject crosses splits")
    torch.manual_seed(config.seed)
    rng = torch.Generator().manual_seed(config.seed)
    model = build_model(**model_spec).to(device)
    details = {
        "model": model_spec,
        "train": asdict(config),
        "sampling": asdict(op),
        "modalities": sorted({case.modality for case in train}),
        "datasets": sorted({case.dataset for case in cases if case.dataset}),
        "train_patients": cohort(train),
        "val_patients": cohort(val),
        "parameters": sum(p.numel() for p in model.parameters()),
        "torch": str(torch.__version__),
        "device": device,
    }
    if init is not None:
        previous, parent = restore(init, device)
        for key in ("train_patients", "val_patients", "sampling", "modalities"):
            if parent[key] != details[key]:
                raise ValueError(f"Incompatible warm-start {key}")
        initialize_adaptive(model, previous)
        details["parent"] = parent
    return train, val, model, rng, details


def fit(
    cases: list[Case],
    op: Sampling,
    model_spec: dict,
    config: TrainConfig,
    output: Path,
    device: str,
    init: Path | None = None,
) -> dict:
    train, val, model, rng, details = prepare_training(cases, op, model_spec, config, device, init)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    output.mkdir(parents=True, exist_ok=True)
    best, history = math.inf, []
    start = perf_counter()
    for epoch in range(1, config.epochs + 1):
        stats = train_epoch(model, optimizer, train, op, config, rng)
        dev = evaluate(model, val, op, config.batch_size, config.central)
        history.append(dict(epoch=epoch, **stats, val=dev["mean"], seconds=perf_counter() - start))
        print(
            f"epoch={epoch} loss={stats['loss']:.6f} val_fg_nrmse={dev['mean']['fg_nrmse']:.6f}",
            flush=True,
        )
        if dev["mean"]["fg_nrmse"] < best:
            best = dev["mean"]["fg_nrmse"]
            details["best_epoch"] = epoch
            torch.save({"details": details, "state_dict": model.state_dict()}, output / "best.pt")
            write_report(output / "validation.json", dev)
        write_report(output / "training.json", {"details": details, "epochs": history})
    return details
