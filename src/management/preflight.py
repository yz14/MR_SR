"""Validate all usable sampling geometries, then exercise a tiny training batch."""

from pathlib import Path

import torch

from ..checkpoints import TrainingState
from ..config import ExperimentConfig
from ..data.volumes import Case, load_volume, read_datasets, read_manifest, select
from ..experiment import prepare_training
from ..operators import Sampling
from ..training import batch_loss, tasks


def resolve_cases(cfg: ExperimentConfig) -> list[Case]:
    data = cfg.data
    if data.manifest:
        cases = read_manifest(Path(data.manifest), Path(data.root), data.modality)
    else:
        cases = read_datasets(Path(data.datasets_root), data.datasets, data.modality)
    for split in ("train", "val"):
        selected = select(cases, split)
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
    for index, case in enumerate(cases, 1):
        # One slice keeps memory bounded and exercises the actual readers and cache.
        volume = load_volume(case, central=1)
        height, width = volume.images.shape[-2:]
        grid = f"{case.split} #{index} ({height} x {width})"
        patch = cfg.preprocessing.patch_size if case.split == "train" else None
        if patch and patch > min(height, width):
            raise ValueError(f"patch_size {patch} exceeds {grid}")
        if case.split == "val" and min(height, width) < 11:
            raise ValueError(f"SSIM needs at least 11 rows and columns in {grid}")
        if cfg.model.name == "haar" and ((patch or height) % 2 or (patch or width) % 2):
            raise ValueError(f"Haar requires even input dimensions in {grid}")
        for op in operators:
            if height % op.sy or width % op.sx:
                raise ValueError(
                    f"{grid} incompatible with scale [sx={op.sx}, sy={op.sy}]"
                )
            volume.observe(op)


def check_training(cfg: ExperimentConfig, cases: list[Case]) -> None:
    """No optimizer step, output directory, or test-set reads."""
    train_cfg = cfg.train_config()
    op = cfg.degradation.sampling()
    init = Path(cfg.model.init_checkpoint) if cfg.model.init_checkpoint else None
    train, val, model, rng, info = prepare_training(
        cases, op, cfg.model.spec(), train_cfg, cfg.runtime.device, init
    )
    state = TrainingState.create(
        model, rng, info, cfg.optimization(), cfg.checkpoint.policy(), train, val
    )
    operators = cfg.degradation.train_operators()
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
    print(
        f"Check passed. train={len(train)}, val={len(val)}, parameters={info['parameters']}, "
        f"device={cfg.runtime.device}, precision={cfg.runtime.precision()}, "
        f"training scales={list(dict.fromkeys((o.sx, o.sy) for o in operators))}"
    )
