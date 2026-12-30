"""Keep each training run independent and export validation results for comparison."""

import csv
import hashlib
import json
import platform
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from ..config import ExperimentConfig, LoadedConfig
from ..config.settings import PROJECT
from ..data.catalog import LISTS, dataset_path
from ..data.volumes import Case, select
from ..experiment import cohort, write_report


def allocate(cfg: ExperimentConfig) -> Path:
    exp = cfg.experiment
    root = Path(exp.output_root)
    parent = root / exp.group / exp.name
    if not parent.resolve().is_relative_to(root):
        raise ValueError("Experiment directory escapes output_root")
    parent.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + f"_seed{exp.seed}"
    # mkdir is the reservation. Even simultaneous invocations must never share weights.
    counter = 1
    while True:
        run = parent / (stem if counter == 1 else f"{stem}_{counter}")
        try:
            run.mkdir()
            return run
        except FileExistsError:
            counter += 1


def python_sources():
    return [PROJECT / "main.py", *sorted((PROJECT / "src").rglob("*.py"))]


def _environment(device: str) -> dict:
    def git(*args):
        try:
            return subprocess.check_output(
                ["git", *args], cwd=PROJECT, stderr=subprocess.DEVNULL, timeout=5
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    revision = git("rev-parse", "HEAD")
    changes = git("status", "--porcelain")
    # Include uncommitted Python sources, without saving diffs or local filenames.
    code = hashlib.sha256()
    for path in python_sources():
        code.update(path.relative_to(PROJECT).as_posix().encode())
        code.update(hashlib.sha256(path.read_bytes()).digest())
    return {
        "python": platform.python_version(),
        "platform": platform.system(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": device,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device)
        if torch.device(device).type == "cuda"
        else None,
        "git_commit": revision.decode("ascii") if revision else None,
        "git_dirty": bool(changes) if changes is not None else None,
        "code_sha256": code.hexdigest(),
    }


def _splits(cfg: ExperimentConfig, cases: list[Case]) -> dict:
    """Summarize the actual selected cohorts and fingerprint their source lists."""
    data = cfg.data
    if data.manifest:
        lists = {"manifest": Path(data.manifest)}
    else:
        lists = {
            f"{name}/{split}": dataset_path(Path(data.datasets_root), name)
            / "splits"
            / filename
            for name in data.datasets
            for split, filename in LISTS.items()
            if cfg.experiment.mode != "overfit" or split == "train"
        }
    result = {
        "list_sha256": {
            key: hashlib.sha256(p.read_bytes()).hexdigest()
            for key, p in lists.items()
            if p.is_file()
        }
    }
    for split in ("train",) if cfg.experiment.mode == "overfit" else ("train", "val"):
        subset = select(cases, split)
        patients = cohort(subset)
        result[split] = {
            "sequences": len(subset),
            "patients": len(patients),
            "cohort_sha256": hashlib.sha256("\n".join(patients).encode()).hexdigest(),
            "kspace_sequences": sum(
                c.kspace_path is not None or c.format == "kspace" for c in subset
            ),
        }
    return result


def snapshot(run: Path, loaded: LoadedConfig, cases: list[Case]) -> None:
    cfg = loaded.settings
    (run / "config.json").write_bytes(loaded.original)
    if loaded.base is not None:
        (run / "config_base.json").write_bytes(loaded.base)
    write_report(run / "config_resolved.json", cfg.model_dump())
    write_report(run / "environment.json", _environment(cfg.runtime.device))
    write_report(run / "splits.json", _splits(cfg, cases))


def epoch_report(run: Path, lr: float) -> dict:
    """Read fit's history, using its selected epoch for every summary metric."""
    history = json.loads((run / "training.json").read_text(encoding="utf-8"))
    details = history["details"]
    best = details["best_epoch"]
    rows = []
    for entry in history["epochs"]:
        train = {k: v for k, v in entry.items() if k != "val"}
        val = {f"val_{k}": v for k, v in entry["val"].items()}
        rows.append({**train, "lr": train.get("lr", lr), **val})
    with (run / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    selected = next(row for row in rows if row["epoch"] == best)
    return {
        "parameters": details["parameters"],
        "best_epoch": best,
        **(
            {"resumed_epoch": details["resumed_epoch"]}
            if "resumed_epoch" in details
            else {}
        ),
        **{k: selected[k] for k in ("val_fg_nrmse", "val_psnr_db", "val_ssim")},
    }


def _upgrade_index(target: Path, columns: list[str], previous: list[list[str]]) -> None:
    """Extend only known earlier tables, retaining all existing cells."""
    with target.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, None)
        if header == columns:
            return
        if header not in previous:
            raise ValueError(f"Unexpected columns in {target}")
        rows = list(reader)
    if any(len(row) != len(header) for row in rows):
        raise ValueError(f"Unexpected row length in {target}")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            blanks = [""] * (len(columns) - len(header))
            writer.writerows(row + blanks for row in rows)
        path.replace(target)
    finally:
        path.unlink(missing_ok=True)


def index_run(run: Path, cfg: ExperimentConfig, status: str, metrics: dict) -> None:
    exp = cfg.experiment
    root = Path(exp.output_root)
    fields = {
        "group": exp.group,
        "name": exp.name,
        "run_id": run.name,
        "status": status,
        "model": cfg.model.name,
        "width": cfg.model.params.width,
        "depth": cfg.model.params.depth,
        "seed": exp.seed,
        "datasets": "+".join(cfg.data.datasets) or "CSV",
        "modality": cfg.data.modality or "",
        "central_slices": cfg.data.central_slices,
        "family": cfg.degradation.family,
        "scale": "x".join(map(str, cfg.degradation.scale)),
        "random_scales": ",".join(map(str, cfg.degradation.random_scales)),
        "swap_axes": cfg.degradation.swap_axes,
        "tasks": ",".join(cfg.training.tasks),
        "noise_max": cfg.augmentation.noise_max,
        "auxiliary": cfg.loss.auxiliary,
        "epochs": cfg.training.epochs,
        "batch_size": cfg.training.batch_size,
        "lr": cfg.optimizer.lr,
        "patch_size": cfg.preprocessing.patch_size,
        "parameters": None,
        "best_epoch": None,
        "val_fg_nrmse": None,
        "val_psnr_db": None,
        "val_ssim": None,
        "directory": run.relative_to(root).as_posix(),
    }
    previous = [list(fields)]
    fields.update(
        kernel_size=cfg.model.params.kernel_size,
        residual_scale=cfg.model.params.residual_scale,
        frequency_cutoff=cfg.degradation.frequency_cutoff,
        random_cutoff=",".join(map(str, cfg.degradation.random_cutoff or ())),
        noise_probability=cfg.augmentation.noise_probability,
        noise_min=cfg.augmentation.noise_min,
        optimizer=cfg.optimizer.name,
        weight_decay=cfg.optimizer.weight_decay,
        scheduler=cfg.scheduler.name,
        gradient_clip=cfg.training.gradient_clip,
        precision=cfg.runtime.precision(),
        deterministic=cfg.runtime.deterministic,
        resumed_epoch=None,
    )
    previous.append(list(fields))
    fields.update(
        flip_x_probability=cfg.augmentation.flip_x_probability,
        flip_y_probability=cfg.augmentation.flip_y_probability,
        rotate90_probability=cfg.augmentation.rotate90_probability,
        prefetch=cfg.data.prefetch,
        degradation_device=cfg.preprocessing.degradation_device,
        chunk_slices=cfg.preprocessing.chunk_slices,
        input_pairs=cfg.debug.input_pairs,
    )
    fields.update(metrics)
    # Prevent user-specified dataset or modality names being treated as spreadsheet formulas.
    for key, value in fields.items():
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            fields[key] = "'" + value
    target = root / "experiments.csv"
    with FileLock(str(target) + ".lock", timeout=15):
        exists = target.exists() and target.stat().st_size > 0
        if exists:
            _upgrade_index(target, list(fields), previous)
        with target.open("a", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(fields))
            if not exists:
                writer.writeheader()
            writer.writerow(fields)
