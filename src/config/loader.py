"""Load one standalone file or one overlay. Defaults apply after the merge."""

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from .settings import PROJECT, ExperimentConfig


@dataclass(frozen=True)
class LoadedConfig:
    settings: ExperimentConfig
    original: bytes
    base: bytes | None = None


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON number {text}")
    return value


def _local_path(path: Path, *, reserve: int = 0) -> Path:
    """Use extended absolute paths for long Windows runs, including their saved inputs."""
    resolved = path.resolve()
    value = str(resolved)
    if (
        os.name == "nt"
        and len(value) + reserve > 250
        and not value.startswith("\\\\?\\")
    ):
        if value.startswith("\\\\"):
            value = "UNC\\" + value[2:]
        return Path("\\\\?\\" + value)
    return resolved


def _read(path: Path) -> tuple[dict, bytes]:
    raw = _local_path(path).read_bytes()
    try:
        obj = json.loads(
            raw.decode("utf-8-sig"),
            object_pairs_hook=_unique,
            parse_constant=_finite,
            parse_float=_finite,
        )
        if not isinstance(obj, dict):
            raise ValueError("Expected a JSON object")
        if not isinstance(obj.pop("$schema", ""), str):
            raise ValueError("$schema must be a string")
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return obj, raw


def _merge(base: dict, overlay: dict) -> dict:
    result = base.copy()
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            # Switching a scheduler changes its accepted parameters completely.
            if (
                key == "scheduler"
                and "name" in value
                and value["name"] != base[key].get("name")
            ):
                result[key] = value
                continue
            value = _merge(base[key], value)
        result[key] = value
    return result


def load_config(path: Path, project: Path = PROJECT) -> LoadedConfig:
    """Only extends is relative to the file. Run paths are anchored at the repository."""
    obj, raw = _read(path)
    base_raw = None
    if "extends" in obj:
        parent = obj.pop("extends")
        if not isinstance(parent, str) or not parent.strip():
            raise ValueError("extends must be a non-empty local file path")
        parent_path = (path.parent / parent).resolve()
        if parent_path == path.resolve():
            raise ValueError("A config cannot extend itself")
        base, base_raw = _read(parent_path)
        if "extends" in base:
            raise ValueError("Only one level of extends is supported")
        # Validate the base on its own, but merge its original, sparse values.
        ExperimentConfig.model_validate(base)
        obj = _merge(base, obj)

    cfg = ExperimentConfig.model_validate(obj)
    for section, fields in (
        (cfg.experiment, ("output_root",)),
        (cfg.data, ("datasets_root", "manifest", "root")),
        (cfg.model, ("init_checkpoint",)),
        (cfg.checkpoint, ("resume_from",)),
    ):
        for name in fields:
            value = getattr(section, name)
            if value is not None:
                # Leave room for the group, experiment, run id and generated reports.
                reserve = 0
                if name == "output_root":
                    reserve = len(cfg.experiment.group) + len(cfg.experiment.name) + 78
                setattr(
                    section, name, str(_local_path(project / value, reserve=reserve))
                )
    return LoadedConfig(cfg, raw, base_raw)
