"""Verify distributions against the exact data that reached the network."""

import json
import math

import numpy as np
import pytest
import torch

from debug_support import load, rows, saved, same_training
from src.diagnostics.augmentation import Intensities
from src.management.runner import execute


def test_actual_windows_noise_scale_and_uneven_batches(tmp_path, base):
    raw = np.random.default_rng(6).random((5, 16, 24), dtype="f4")
    raw[1] = 0
    np.save(tmp_path / "0.npy", raw)
    base.update(
        training={"batch_size": 2},
        data=dict(base["data"], prefetch=True),
        degradation={"random_scales": [2, 4], "random_cutoff": [0.6, 0.9]},
        augmentation={
            "flip_x_probability": 1.0,
            "rotate90_probability": 1.0,
            "noise_probability": 1.0,
            "noise_min": 0.01,
            "noise_max": 0.08,
        },
        preprocessing={"patch_size": 8},
    )
    plain = execute(load(tmp_path, base))
    base["debug"] = {
        "augmentation_stats": {"enabled": True},
        "prediction_preview": {"enabled": True, "train_samples": 15, "val_samples": 0},
    }
    run = execute(load(tmp_path, base))
    same_training(plain, run)
    root = run / "debug/augmentation"
    assert not (run / "debug/evaluation").exists()
    windows = rows(root / "windows.csv")
    assert len(windows) == 5 and sorted(int(w["slice"]) for w in windows) == list(range(5))
    assert sum(int(w["low_foreground"]) for w in windows) == 1
    by_slice = {int(w["slice"]): w for w in windows}
    actual = saved(run / "debug/predictions/train_samples.pt")["pairs"]
    stats = rows(root / "sequences.csv")
    assert len(stats) == 3
    for s in stats:
        assert s["height"] == "24" and s["width"] == "16" and s["batches"] == "3"
        assert (s["flip_x"], s["flip_y"], s["rotate90"]) == ("1", "0", "1")
        assert s["noisy"] == "4" and s["nonzero_level"] == "5"
        assert s["empty_windows"] == s["blank_slices"] == "1"
        assert float(s["hr_mean"]) == pytest.approx(float(raw.mean()))
        assert float(s["hr_p50"]) == pytest.approx(float(np.median(raw)))
        selected = [(pair, info) for pair, info in actual if info["task"] == s["task"]]
        assert len(selected) == 5
        for _, info in selected:
            assert float(s["scale"]) == info["normalization"]
            assert float(s["cutoff"]) == info["cutoff"]
            assert [int(s["task_sx"]), int(s["task_sy"])] == info["scale_xy"]
            w = by_slice[info["slice"]]
            assert float(w[s["task"] + "_sigma"]) == info["noise_sigma"]
            assert float(w[s["task"] + "_relative_noise"]) == info["noise_relative"]
            assert info["crop_xy"] == [int(w["x"]), int(w["y"])] and int(w["step"]) == info["step"]
        assert float(s["sigma_mean"]) == pytest.approx(
            np.mean([i["noise_sigma"] for _, i in selected])
        )
        x, y = torch.stack([pair for pair, _ in selected]).unbind(1)
        assert float(s["input_mean"]) == pytest.approx(float(x.mean()))
        assert float(s["input_std"]) == pytest.approx(float(x.std(unbiased=False)))
        assert float(s["input_mae"]) == pytest.approx(float((x - y).abs().mean()))
        assert float(s["input_psnr_db"]) == pytest.approx(
            -10 * math.log10(float((x - y).square().mean()))
        )
    table = rows(root / "epochs.csv")
    assert len(table) == 6
    for row in table:
        assert row["sequences"] == "1" and row["slices"] == "5"
        assert float(row["noise_rate"]) == 0.8 and float(row["low_foreground_rate"]) == 0.2
        assert sum(json.loads(row["scale_counts"]).values()) == 1
    assert all("patient-" not in p.read_text() for p in root.glob("*.csv"))


def test_bounded_sampling_full_moments_and_single_xy_task(tmp_path, base):
    x = torch.linspace(0, 1, 4 * 200 * 250).reshape(4, 1, 200, 250)
    dist = Intensities(4)
    dist.add(x[:3])
    dist.add(x[3:])
    data = dist.row("x")
    assert data["x_quantile_pixels"] <= 65536 and data["x_p50"] == pytest.approx(0.5, abs=0.001)
    assert data["x_std"] == pytest.approx(x.std(unbiased=False).item())
    base.update(
        training={"tasks": ["xy"]},
        degradation={"family": "B", "scale": [3, 2]},
        debug={"augmentation_stats": {"enabled": True}},
    )
    root = execute(load(tmp_path, base)) / "debug/augmentation"
    (seq,) = rows(root / "sequences.csv")
    assert seq["cutoff"] == "" and seq["noisy"] == "0" and seq["task"] == "xy"
    assert seq["sx"] == "3" and seq["sy"] == "2"
    assert all(w["x"] == w["y"] == "" for w in rows(root / "windows.csv"))
    assert not (root.parent / "predictions").exists()
    base["debug"]["augmentation_stats"]["save_windows"] = False
    compact = execute(load(tmp_path, base)) / "debug/augmentation"
    assert not (compact / "windows.csv").exists()
    for filename in ("epochs.csv", "sequences.csv"):
        assert rows(root / filename) == rows(compact / filename)
