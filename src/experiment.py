"""Run bookkeeping and checkpoint selection. Only development NRMSE selects weights."""

import json
import math
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from torch import nn

from .checkpoints import CheckpointPolicy, TrainingState
from .data.volumes import Case, select
from .diagnostics import training_observers
from .evaluation import evaluate, patient_key
from .inference import build_policy
from .input_preview import InputPreview
from .models import build_model
from .operators import Sampling
from .optimization import Optimization
from .paths import local_path
from .training import TrainConfig, initialize_adaptive, train_epoch

if TYPE_CHECKING:
    from .config.settings import Debug
    from .inference.options import Inference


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
    *,
    training_only: bool = False,
    inference: "Inference | None" = None,
) -> tuple[list[Case], list[Case], nn.Module, torch.Generator, dict]:
    """Shared initialization for training and a write-free preflight."""
    train = select(cases, "train")
    val = [] if training_only else select(cases, "val")
    if set(cohort(train)) & set(cohort(val)):
        raise ValueError("Subject crosses splits")
    torch.manual_seed(config.seed)
    rng = torch.Generator().manual_seed(config.seed)
    model = build_model(**model_spec).to(device)
    details = {
        "model": model_spec,
        "train": asdict(config),
        "sampling": op.spec(),
        "modalities": sorted({case.modality for case in train}),
        "datasets": sorted({case.dataset for case in cases if case.dataset}),
        "train_patients": cohort(train),
        "val_patients": cohort(val),
        "parameters": sum(p.numel() for p in model.parameters()),
        "torch": str(torch.__version__),
        "device": device,
    }
    # Keep the historical details schema when the new options are at defaults.
    if inference is not None and inference.enabled:
        details["inference"] = inference.model_dump()
    defaults = TrainConfig()
    for key in ("noise_min", "noise_probability", "random_cutoff", "online"):
        if getattr(config, key) == getattr(defaults, key):
            details["train"].pop(key)
    if init is not None:
        previous, parent = restore(init, device)
        for key in ("train_patients", "val_patients", "sampling", "modalities"):
            if training_only and key != "sampling" and set(details[key]) <= set(parent[key]):
                continue
            if parent[key] != details[key]:
                raise ValueError(f"Incompatible warm-start {key}")
        for key, default in (
            ("kernel_size", 3),
            ("residual_scale", 0.1),
            ("width", 32),
            ("depth", 4),
        ):
            if parent["model"].get(key, default) != model_spec.get(key, default):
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
    options: Optimization | None = None,
    checkpoint: CheckpointPolicy = CheckpointPolicy(),
    prefetch: bool = False,
    preview_pairs: int = 0,
    debug: "Debug | None" = None,
    trace=None,
    inference: "Inference | None" = None,
) -> dict:
    if init is not None and checkpoint.resume_from:
        raise ValueError("Cannot both initialize and resume")
    train, val, model, rng, details = prepare_training(
        cases, op, model_spec, config, device, init, inference=inference
    )
    policy = build_policy(inference, device)
    state = TrainingState.create(
        model, rng, details, options or Optimization(), checkpoint, train, val
    )
    paired = debug is not None and (
        debug.train_eval.enabled or debug.evaluation.baseline or debug.evaluation.per_patient
    )
    if debug is not None and (
        debug.health.enabled
        or debug.prediction_preview.enabled
        or debug.model_probes.enabled
        or debug.deep_probes.enabled
        or debug.activations.enabled
        or debug.module_updates.enabled
        or debug.gradient_conflict.enabled
        or paired
        or debug.augmentation_stats.enabled
        or debug.lineage.enabled
    ):
        output = local_path(output, reserve=60)
    output.mkdir(parents=True, exist_ok=True)
    history = state.history
    if trace is not None:
        trace.start(len(history))
    if config.online != TrainConfig().online and any(
        case.kspace_path is not None or case.format == "kspace" for case in train
    ):
        print("Raw k-space: using CPU degradation without image flips or rotation.", flush=True)
    if state.best_report is not None:
        if checkpoint.save_best:
            state.export_best(output)
        write_report(output / "validation.json", state.best_report)
        write_report(output / "training.json", {"details": details, "epochs": history})
        print(f"Resuming from epoch {len(history)}", flush=True)
    elapsed = history[-1]["seconds"] if history else 0
    start = perf_counter()
    first_epoch = len(history) + 1
    health = predictions = probes = None
    evaluation = augmentation = None
    modules = conflicts = None
    if paired:
        from .diagnostics.cohort import EvaluationMonitor

        evaluation = EvaluationMonitor(output, train, val, config, op, model_spec["name"], debug)
    if debug is not None and debug.augmentation_stats.enabled:
        from .diagnostics.augmentation import AugmentationMonitor

        augmentation = AugmentationMonitor(output, debug.augmentation_stats)
    if debug is not None:
        preview_pairs = preview_pairs or debug.input_pairs
        modules, conflicts = training_observers(output, model, debug, model_spec, train, op, config)
    if debug is not None and debug.health.enabled:
        from .diagnostics.health import HealthMonitor

        health = HealthMonitor(output, debug.health)
    if debug is not None and (debug.model_probes.enabled or debug.deep_probes.enabled):
        from .diagnostics.predictions import isolated_rng
        from .diagnostics.probes import ProbeSuite

        probes = ProbeSuite(output, model_spec["name"], config.seed, debug)
    if debug is not None and debug.prediction_preview.enabled:
        from .diagnostics.predictions import PredictionMonitor

        predictions = PredictionMonitor(
            output,
            debug.prediction_preview,
            config,
            state.signature,
            checkpoint.resume_from,
            first_epoch,
        )
    for epoch in range(first_epoch, config.epochs + 1):
        if augmentation is not None:
            augmentation.begin_epoch(epoch)
        if health is not None:
            health.begin_epoch(epoch)
        lr = state.optimizer.param_groups[0]["lr"]
        preview = (
            InputPreview(output, preview_pairs, config.seed, epoch, config.dual_only)
            if preview_pairs and epoch == first_epoch
            else None
        )
        if predictions is not None:
            predictions.start(epoch, preview)
        stats = train_epoch(
            model,
            state.optimizer,
            train,
            op,
            config,
            rng,
            state.update,
            prefetch,
            preview,
            health,
            predictions.sampler if predictions else None,
            augmentation,
            modules,
            epoch,
        )
        if augmentation is not None:
            augmentation.finish_epoch()
        if options is not None:
            stats["lr"] = lr
        if health is not None:
            health.finish_epoch(stats)
        active_probes = probes.start(epoch, config.epochs) if probes else None
        dev = evaluate(
            model,
            val,
            op,
            config.batch_size,
            config.central,
            preview=predictions.validation if predictions else None,
            probes=active_probes,
            audit=evaluation.validation.start(epoch) if evaluation else None,
            policy=policy,
        )
        if active_probes is not None:
            with isolated_rng(state.update.device):
                active_probes.finish()
        if predictions is not None:
            predictions.finish(model)
        if evaluation is not None:
            evaluation.train_eval(epoch, model, policy)
        if conflicts is not None:
            conflicts.sample(model, epoch, config.epochs)
        history.append(
            dict(epoch=epoch, **stats, val=dev["mean"], seconds=elapsed + perf_counter() - start)
        )
        print(
            f"epoch={epoch} loss={stats['loss']:.6f} val_fg_nrmse={dev['mean']['fg_nrmse']:.6f}",
            flush=True,
        )
        if (
            state.best_report is None
            or dev["mean"]["fg_nrmse"] < state.best_report["mean"]["fg_nrmse"]
        ):
            state.record_best(epoch, dev)
            if checkpoint.save_best:
                state.export_best(output)
            write_report(output / "validation.json", dev)
        write_report(output / "training.json", {"details": details, "epochs": history})
        state.finish_epoch(epoch, output, checkpoint)
        if trace is not None:
            trace.advance(epoch, output, checkpoint)
    if trace is not None:
        trace.finish()
    return details
