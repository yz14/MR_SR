"""Validate all usable sampling geometries, then exercise a tiny training batch."""

from dataclasses import replace
from pathlib import Path

import torch

from ..checkpoints import TrainingState
from ..config import ExperimentConfig
from ..data.online import observe
from ..data.volumes import Case, load_volume, read_datasets, read_manifest, select
from ..diagnostics.modules import selected_modules
from ..evaluation import predict
from ..experiment import prepare_training
from ..inference import build_policy
from ..operators import Sampling
from ..training import batch_loss, tasks


def resolve_cases(cfg: ExperimentConfig) -> list[Case]:
    data = cfg.data
    if data.manifest:
        cases = read_manifest(Path(data.manifest), Path(data.root), data.modality)
    else:
        cases = read_datasets(Path(data.datasets_root), data.datasets, data.modality)
    diagnostic = cfg.experiment.mode == "overfit"
    if diagnostic:
        cases = select(cases, "train")[: cfg.overfit.cases]
        if len(cases) < cfg.overfit.cases:
            raise ValueError("overfit.cases exceeds available training sequences")
    for split in ("train",) if diagnostic else ("train", "val"):
        selected = select(cases, split)
        if cfg.inference.enabled and (split == "val" or cfg.debug.train_eval.enabled):
            if any(not c.kspace_path and c.format != "kspace" for c in selected):
                raise ValueError(f"IP-001 inference requires real k-space in {split}")
        if cfg.degradation.family == "B" and any(
            c.kspace_path or c.format == "kspace" for c in selected
        ):
            raise ValueError(f"Raw k-space in {split} requires family F")
    if cfg.model.init_checkpoint and not Path(cfg.model.init_checkpoint).is_file():
        raise ValueError("model.init_checkpoint file not found")
    if cfg.checkpoint.resume_from and not Path(cfg.checkpoint.resume_from).is_file():
        raise ValueError("checkpoint.resume_from file not found")
    return cases


def check_device(device: str) -> None:
    try:
        target = torch.device(device)
        if target.type == "meta":
            raise ValueError("meta devices cannot train")
        torch.empty(0, device=target)
    except (AssertionError, RuntimeError, ValueError) as exc:
        raise ValueError(f"Unavailable runtime.device {device!r}: {exc}") from exc


def _check_grids(
    cases: list[Case], operators: list[Sampling], cfg: ExperimentConfig
) -> None:
    train = cfg.train_config()
    rng = torch.Generator().manual_seed(train.seed)
    device = torch.device(cfg.runtime.device)
    for index, case in enumerate(cases, 1):
        # One slice keeps memory bounded and exercises the actual readers and cache.
        volume = load_volume(case, central=1)
        if cfg.inference.enabled and (case.split == "val" or cfg.debug.train_eval.enabled):
            from ..inference.ip001 import validate_scan

            validate_scan(volume.metadata["shape_shw"], cfg.degradation.sampling())
        height, width = volume.images.shape[-2:]
        grid = f"{case.split} #{index} ({height} x {width})"
        patch = cfg.preprocessing.patch_size if case.split == "train" else None
        if patch and patch > min(height, width):
            raise ValueError(f"patch_size {patch} exceeds {grid}")
        if case.split == "val" and min(height, width) < 11:
            raise ValueError(f"SSIM needs at least 11 rows and columns in {grid}")
        if cfg.model.name == "haar" and ((patch or height) % 2 or (patch or width) % 2):
            raise ValueError(f"Haar requires even input dimensions in {grid}")
        rotation = (
            train.online.rotate90
            if case.split == "train" and volume.kspace is None
            else 0
        )
        for rotated in [False, True] if 0 < rotation < 1 else [rotation == 1]:
            if case.split == "train":
                policy = replace(train.online, rotate90=float(rotated))
                field, _ = policy.prepare(volume, device, rng)
            else:
                field = volume
            h, w = field.images.shape[-2:]
            for op in operators:
                if h % op.sy or w % op.sx:
                    raise ValueError(
                        f"{grid}{' rotated 90 degrees' if rotated else ''} "
                        f"incompatible with scale [sx={op.sx}, sy={op.sy}]"
                    )
                if case.split == "train":
                    observe(
                        field,
                        op,
                        rng,
                        train.online.chunk_slices,
                        train.noise_max,
                        train.noise_min,
                        train.noise_probability,
                    )
                else:
                    volume.observe(op)


def check_training(cfg: ExperimentConfig, cases: list[Case]) -> None:
    """No optimizer step, output directory, or test-set reads."""
    train_cfg = cfg.train_config()
    op = cfg.degradation.sampling()
    init = Path(cfg.model.init_checkpoint) if cfg.model.init_checkpoint else None
    train, val, model, rng, info = prepare_training(
        cases, op, cfg.model.spec(), train_cfg, cfg.runtime.device, init, inference=cfg.inference
    )
    policy = build_policy(cfg.inference, cfg.runtime.device)
    state = TrainingState.create(
        model, rng, info, cfg.optimization(), cfg.checkpoint.policy(), train, val
    )
    operators = cfg.degradation.train_operators()
    selected_modules(model, cfg.debug)
    _check_grids(train, operators, cfg)
    _check_grids(val, [op], cfg)
    # Use a small, aligned synthetic field even when the config requests full slices.
    for geometry in operators:
        h, w = 4 * geometry.sy, 4 * geometry.sx
        ref = torch.linspace(0, 1, h * w).reshape(1, 1, h, w)
        model.zero_grad(set_to_none=True)
        for task in tasks(geometry, train_cfg.dual_only):
            with state.update.autocast():
                value = batch_loss(
                    model,
                    ref.to(cfg.runtime.device),
                    task.degrade(ref).to(cfg.runtime.device),
                    task,
                    (1.0, 1.0),
                    (slice(None), slice(None)),
                    train_cfg.auxiliary,
                )
            if not torch.isfinite(value):
                raise ValueError("Non-finite preflight loss")
            value.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise ValueError("Missing or non-finite preflight gradients")
    if policy is not None:
        # One full scan also exercises the frozen head and the slice transitions.
        volume = load_volume(val[0], central=None)
        if volume.kspace is None:
            raise ValueError("IP-001 inference requires real k-space evaluation data")
        predict(
            model, volume.observe(op), op, volume.spacing, train_cfg.batch_size, policy=policy
        )
    print(
        f"Check passed. train={len(train)}, val={len(val)}, parameters={info['parameters']}, "
        f"device={cfg.runtime.device}, precision={cfg.runtime.precision()}, "
        f"training scales={list(dict.fromkeys((o.sx, o.sy) for o in operators))}"
    )
