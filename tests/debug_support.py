"""Shared comparisons for training diagnostics and independent overfit checks."""

import csv
import json

import torch

from src.config import load_config


def load(tmp_path, base):
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(base), encoding="utf-8")
    return load_config(path, project=tmp_path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def saved(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            if k not in {"seconds", "median_seconds"}:
                equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        for x, y in zip(a, b, strict=True):
            equal(x, y)
    else:
        assert a == b


def same_training(run, other):
    a, b = (saved(p / "last.pt") for p in (run, other))
    for k in (
        "state_dict",
        "best_weights",
        "optimizer",
        "scaler",
        "scheduler",
        "signature",
        "history",
        "best_report",
        "rng",
    ):
        equal(a[k], b[k])
    assert a["details"]["best_epoch"] == b["details"]["best_epoch"]
    assert "debug" not in b["signature"] and "debug" not in b["details"]
