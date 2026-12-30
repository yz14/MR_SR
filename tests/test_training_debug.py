"""Diagnostics are observers. Numerical results must stay identical across resume."""

import random

import numpy as np
import pytest
import torch
from PIL import Image

from debug_support import load, read, rows, same_training
from src.config.settings import Health
from src.diagnostics.health import HealthMonitor
from src.diagnostics.predictions import isolated_inference
from src.management.runner import execute
from src.operators import Sampling
from src.optimization import Optimization, UpdatePolicy
from src.paths import local_path


@pytest.mark.parametrize(
    "device,precision",
    [
        ("cpu", False),
        ("cpu", "bf16"),
        pytest.param(
            "cuda:0",
            True,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
)
def test_exact_training_resume_and_fixed_images(tmp_path, base, device, precision):
    base.update(
        training={"epochs": 2, "gradient_clip": 0.001 if device == "cpu" else None},
        checkpoint={"save_interval": 1},
        runtime={"device": device, "mixed_precision": precision},
        preprocessing={
            "patch_size": 12,
            "degradation_device": "model",
            "chunk_slices": 1,
        },
        degradation={"random_scales": [2, 4], "random_cutoff": [0.6, 0.96]},
        scheduler={"name": "StepLR", "step_size": 1},
        augmentation={
            "noise_min": 0.01,
            "noise_max": 0.02,
            "noise_probability": 0.5,
            "rotate90_probability": 1.0,
            "flip_x_probability": 0.5,
        },
    )
    plain = execute(load(tmp_path, base))
    assert not (plain / "debug").exists()
    base["debug"] = {
        "input_pairs": 6,
        "train_eval": {"enabled": True},
        "evaluation": {"baseline": True, "per_patient": True},
        "augmentation_stats": {"enabled": True},
        "lineage": {"enabled": True},
        "model_probes": {"enabled": True, "interval_epochs": 1, "samples": 1},
        "deep_probes": {"enabled": True, "interval_epochs": 1, "samples": 1},
        "activations": {"enabled": True, "interval_steps": 1},
        "module_updates": {"enabled": True, "interval_steps": 1},
        "gradient_conflict": {"enabled": True, "interval_epochs": 1},
        "health": {"enabled": True, "interval_steps": 1},
        "prediction_preview": {"enabled": True, "train_samples": 6, "val_samples": 1},
    }
    run = execute(load(tmp_path, base))
    same_training(plain, run)
    base["checkpoint"]["resume_from"] = str(run / "epoch_0001.pt")
    restarted = execute(load(tmp_path, base))
    same_training(run, restarted)
    for folder in ("deep_probes", "activations", "module_updates", "gradient_conflict"):
        for path in (run / "debug" / folder).glob("*.csv"):
            segment = rows(restarted / "debug" / folder / path.name)
            assert segment and segment == [r for r in rows(path) if r["epoch"] == "2"]
        history = rows(restarted / "debug/history" / (folder + ".csv"))
        assert [{k: v for k, v in r.items() if k != "run_id"} for r in history] == rows(
            run / "debug" / folder / "summary.csv"
        )
    for folder in ("evaluation", "augmentation"):
        for filename in (
            ("sequences.csv", "summary.csv")
            if folder == "evaluation"
            else ("sequences.csv", "windows.csv", "epochs.csv")
        ):
            full = rows(run / "debug" / folder / filename)
            segment = rows(restarted / "debug" / folder / filename)
            assert segment and segment == [
                item for item in full if item["epoch"] == "2"
            ]
    assert read(restarted / "lineage.json")["parent"]["linked"]
    root = run / "debug" / "predictions"
    resume = restarted / "debug" / "predictions"
    a, b = read(root / "samples.json"), read(resume / "samples.json")
    probes = rows(run / "debug/probes/metrics.csv")
    assert probes[1:] == rows(restarted / "debug/probes/metrics.csv")
    assert len(probes) == 2 and probes[0]["base_rmse"] == probes[1]["base_rmse"]
    for item in probes:
        assert int(item["case_number"]) == a["val"][0]["case_number"]
        assert int(item["slice"]) == a["val"][0]["slice"]
        assert item["weight_mean"] == "0.5" and item["weight_std"] == "0.0"
        assert "patient-" not in str(item) and str(tmp_path) not in str(item)
    assert a == b and a["train_source_epoch"] == 1
    assert a["train"] == read(run / "input_preview.json")["pairs"]
    assert all(
        i["input_hw"] == [12, 12] and "rotate90" in i["geometry"] for i in a["train"]
    )
    assert len(a["val"]) == 1 and a["val"][0]["input_hw"] == [16, 24]
    assert a["val"][0]["geometry"] == [] and a["val"][0]["task"] == "xy"
    assert read(root / "epoch_0002.json") == read(resume / "epoch_0002.json")
    assert (root / "index.html").is_file()
    for split in ("train", "val"):
        first = root / split / "epoch_0001.png"
        second = root / split / "epoch_0002.png"
        assert second.read_bytes() == (resume / split / second.name).read_bytes()
        with Image.open(first) as one, Image.open(second) as two:
            assert one.size == two.size
            first_pixels, second_pixels = np.array(one), np.array(two)
            # The input, reference, and baseline error are invariant across epochs.
            for i in (0, 2, 3):
                y = 110 + i * 202
                assert np.array_equal(
                    first_pixels[y : y + 196], second_pixels[y : y + 196]
                )
        assert (root / "epoch_0001.html").is_file()
    for path in root.glob("*.json"):
        assert (
            "patient-" not in path.read_text() and str(tmp_path) not in path.read_text()
        )
    if device == "cpu" and precision is False:
        base["debug"] = {}
        no_debug = execute(load(tmp_path, base))
        same_training(plain, no_debug)
        base["debug"] = {
            "prediction_preview": {"enabled": True},
            "model_probes": {"enabled": True, "samples": 1},
        }
        base["checkpoint"]["resume_from"] = str(plain / "epoch_0001.pt")
        late = execute(load(tmp_path, base))
        same_training(plain, late)
        assert probes[1:] == rows(late / "debug/probes/metrics.csv")
        assert read(late / "debug/predictions/samples.json")["train_source_epoch"] == 2


def test_health_before_clip_and_weighted_losses(tmp_path, base):
    np.save(
        tmp_path / "0.npy", np.random.default_rng(1).random((5, 16, 24), dtype="f4")
    )
    base.update(
        training={"batch_size": 2, "gradient_clip": 1e-5},
        loss={"auxiliary": 0.2},
        debug={
            "health": {"enabled": True, "interval_steps": 1, "update_interval_steps": 2}
        },
    )
    run = execute(load(tmp_path, base))
    health = run / "debug/health"
    steps = rows(health / "steps.csv")
    (epoch,) = rows(health / "epochs.csv")
    assert len(steps) == 3 and float(epoch["clip_ratio"]) == 1.0
    assert float(steps[0]["grad_norm"]) > 1e-5 and steps[0]["clipped"] == "True"
    assert (
        float(steps[0]["update_ratio"]) > 0
        and steps[1]["update_ratio"]
        and not steps[2]["update_ratio"]
    )
    assert float(steps[0]["input_mae"]) > 0 and steps[0]["residual_rms"]
    assert rows(health / "modules.csv")[0]["module"].startswith("shared.")
    assert not (run / "debug/predictions").exists()
    assert epoch["loss_x_v"] == epoch["loss_y_u"] == epoch["loss_xy_corner"] == ""
    for task, parts in (("x", ["u"]), ("y", ["v"]), ("xy", ["u", "v", "c1", "c2"])):
        k = "loss_" + task
        expected = sum(float(s[k]) * n for s, n in zip(steps, [2, 2, 1])) / 5
        assert float(epoch[k]) == pytest.approx(expected)
        mean = sum(float(epoch[k + "_" + part]) for part in parts) / len(parts)
        assert float(epoch[k + "_aux"]) == pytest.approx(mean)
        assert float(epoch[k]) == pytest.approx(float(epoch[k + "_rec"]) + 0.2 * mean)
    total = sum(float(epoch["loss_" + k]) for k in ("x", "y", "xy")) / 3
    assert total == pytest.approx(read(run / "training.json")["epochs"][0]["loss"])
    assert total == pytest.approx(
        float(epoch["loss_reconstruction"]) + float(epoch["loss_auxiliary_weighted"])
    )
    assert float(epoch["loss_auxiliary_weighted"]) == pytest.approx(
        0.2 * float(epoch["loss_auxiliary"])
    )
    assert "frequent_clipping" in (health / "warnings.jsonl").read_text()


def test_kspace_no_auxiliary_and_exact_preview(tmp_path, base):
    from src.data.volumes import Case, load_volume, intensity
    from src.experiment import fit, restore
    from src.training import TrainConfig

    cases = []
    for i, split in enumerate(("train", "val")):
        path = tmp_path / f"raw{i}.npy"
        rng = np.random.default_rng(i)
        raw = rng.normal(size=(1, 2, 16, 24)) + 1j * rng.normal(size=(1, 2, 16, 24))
        np.save(path, raw.astype("complex64"))
        cases.append(Case(split, split, "T1", path, "kspace", kspace_path=path))
    base["debug"] = {
        "health": {"enabled": True},
        "train_eval": {"enabled": True},
        "evaluation": {"baseline": True, "per_patient": True},
        "augmentation_stats": {"enabled": True},
        "model_probes": {"enabled": True},
        "deep_probes": {"enabled": True},
        "gradient_conflict": {"enabled": True},
        "prediction_preview": {"enabled": True},
    }
    run = tmp_path / "kspace"
    cfg = load(tmp_path, base).settings
    op = Sampling("F", 2, 2, cutoff=0.9)
    fit(cases, op, cfg.model.spec(), TrainConfig(), run, "cpu", debug=cfg.debug)
    run = local_path(run, reserve=60)
    (epoch,) = rows(run / "debug/health/epochs.csv")
    assert (
        epoch["loss_auxiliary"]
        == epoch["loss_xy_aux"]
        == epoch["loss_auxiliary_weighted"]
        == ""
    )
    assert float(epoch["loss_total"]) == pytest.approx(
        float(epoch["loss_reconstruction"])
    )
    root = run / "debug/predictions"
    samples = read(root / "samples.json")
    assert all(p["source"] == "kspace" for p in samples["train"] + samples["val"])
    model, _ = restore(run / "best.pt", "cpu")
    volume = load_volume(cases[1], None)
    observed = volume.observe(op)
    factor = intensity(observed)
    lifted = op.lift(observed / factor)
    with torch.inference_mode():
        pred = model(lifted, op, volume.spacing).image
    expected = float((pred - volume.images / factor).abs().mean())
    assert read(root / "epoch_0001.json")["val"][0]["prediction_mae"] == expected
    (item,) = rows(run / "debug/probes/metrics.csv")
    assert item["source"] == "kspace" and item["corner_rms"] and item["xy_rmse"]
    (deep,) = rows(run / "debug/deep_probes/metrics.csv")
    assert deep["source"] == "kspace" and deep["residual_rms_ratio"]
    assert not any(deep[k] for k in ("u_cosine", "oracle_rmse", "base_error_fraction"))
    pairs = rows(run / "debug/gradient_conflict/pairs.csv")
    assert len(pairs) == 3 and all(p["kind"] == "task" for p in pairs)
    assert all(
        r["objective"] == "total"
        for r in rows(run / "debug/gradient_conflict/objectives.csv")
    )
    for sample in rows(run / "debug/evaluation/sequences.csv"):
        assert sample["source"] == "kspace" and sample["base_mae"]
        assert sample["corner_rmse"] == sample["base_known_rmse"] == ""
        assert float(sample["cutoff"]) == 0.9
    for sample in rows(run / "debug/augmentation/sequences.csv"):
        assert sample["source"] == "kspace" and sample["rotate90"] == "0"
    assert item["constraint_rms"] == item["target_u_rms"] == item["corner_rmse"] == ""
    assert float(item["sr_rmse"]) == pytest.approx(
        float((pred - volume.images / factor).square().mean().sqrt())
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_amp_overflow_skips_and_recovers(tmp_path):
    device = torch.device("cuda:0")
    model = torch.nn.Linear(4, 1).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    update = UpdatePolicy(device, Optimization(precision="fp16", gradient_clip=0.1))
    health = HealthMonitor(
        tmp_path, Health(enabled=True, interval_steps=1, loss_breakdown=False)
    )
    health.begin_epoch(1)
    before = model.weight.detach().clone()
    for i in (1, 2):
        health.begin_step(i)
        optimizer.zero_grad(set_to_none=True)
        x = torch.ones((1, 4), device=device)
        y = model(x)
        loss = y.square().mean()
        health.observe(Sampling(), y, y, y, loss, None)
        update.backward(loss)
        if i == 1:
            model.weight.grad.fill_(float("inf"))
        update.step(model, optimizer, health)
        assert torch.equal(before, model.weight) == (i == 1)
    health.finish_epoch(dict(steps=2, slices=2, loss=0.0))
    first, second = rows(tmp_path / "debug/health/steps.csv")
    assert first["amp_skipped"] == "True" and first["grad_nonfinite"] == "1"
    assert second["amp_skipped"] == "False" and "loss_x" not in second
    assert rows(tmp_path / "debug/health/epochs.csv")[0]["amp_skipped_steps"] == "1"


def test_interval_val_only_and_no_extra_validation(tmp_path, base, monkeypatch):
    from src.models.ip001 import Relay

    calls = []
    forward = Relay.forward

    def count(self, *args, **kwargs):
        if not self.training:
            calls.append(args[0].shape)
        return forward(self, *args, **kwargs)

    monkeypatch.setattr(Relay, "forward", count)
    base.update(
        training={"epochs": 4, "batch_size": 2, "tasks": ["xy"]},
        debug={
            "model_probes": {"enabled": True, "interval_epochs": 3},
            "prediction_preview": {
                "enabled": True,
                "train_samples": 0,
                "interval_epochs": 3,
                "fixed_samples": False,
                "save_png": False,
                "show_error_maps": False,
            },
        },
    )
    cfg = load(tmp_path, base)
    assert execute(cfg, check=True) is None
    assert not (tmp_path / "runs").exists()
    run = execute(cfg)
    assert len(calls) == 4
    summary = rows(run / "debug/probes/summary.csv")
    assert [(i["epoch"], i["samples"]) for i in summary] == [
        ("1", "2"),
        ("3", "2"),
        ("4", "2"),
    ]
    assert len({i["base_rmse"] for i in summary}) == 1
    root = run / "debug/predictions"
    assert not (root / "train_samples.pt").exists() and not (root / "val").exists()
    assert sorted(f.name for f in root.glob("epoch_*.json")) == [
        f"epoch_{e:04d}.json" for e in (1, 3, 4)
    ]
    assert "data:image/png;base64" in (root / "epoch_0003.html").read_text(
        encoding="utf-8"
    )
    assert "train" not in read(root / "epoch_0001.json")["samples"]
    assert not (run / "debug/health").exists()


@pytest.mark.parametrize("model,corner", [("direct", False), ("three", True)])
def test_non_relay_and_png_only(tmp_path, base, model, corner):
    base["model"]["name"] = model
    base.update(
        training={"tasks": ["xy"]},
        degradation={"family": "B"},
        debug={
            "health": {
                "enabled": True,
                "module_gradients": False,
                "parameter_updates": False,
            },
            "prediction_preview": {
                "enabled": True,
                "val_samples": 0,
                "save_html": False,
            },
        },
    )
    run = execute(load(tmp_path, base))
    (epoch,) = rows(run / "debug/health/epochs.csv")
    assert not epoch["loss_x"] and not epoch["loss_y"]
    assert (
        bool(epoch["loss_xy_corner"]) == corner and bool(epoch["loss_xy_aux"]) == corner
    )
    assert (
        not epoch["update_ratio_mean"]
        and not (run / "debug/health/modules.csv").exists()
    )
    assert (
        not list(run.rglob("*.html"))
        and (run / "debug/predictions/train/epoch_0001.png").is_file()
    )


def test_isolated_inference_preserves_random_streams_and_buffers():
    model = torch.nn.Sequential(torch.nn.BatchNorm2d(2), torch.nn.Dropout()).train()
    model[1].eval()
    py, np_state, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    with pytest.raises(RuntimeError, match="probe"):
        with isolated_inference(model):
            assert not model.training and not torch.is_grad_enabled()
            random.random()
            np.random.random()
            torch.rand(1)
            model[0].running_mean.add_(1)
            raise RuntimeError("probe")
    assert random.getstate() == py and torch.equal(cpu, torch.get_rng_state())
    assert (
        np.array_equal(np.random.get_state()[1], np_state[1])
        and np.random.get_state()[2:] == np_state[2:]
    )
    assert model.training and model[0].training and not model[1].training
    assert not model[0].running_mean.any()


@pytest.mark.parametrize("kind", ["loss", "gradient", "parameter"])
def test_nonfinite_alert(tmp_path, kind):
    monitor = HealthMonitor(tmp_path, Health(enabled=True))
    monitor.begin_epoch(2)
    monitor.begin_step(1)
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    val = model(torch.ones(1, 1))
    val.mean().backward()
    with pytest.raises(FloatingPointError, match="nonfinite_" + kind):
        if kind == "loss":
            monitor.observe(Sampling(), val, val, val, val.mean() * float("nan"), None)
        if kind == "gradient":
            model.weight.grad.fill_(float("inf"))
        else:
            model.weight.data.fill_(float("nan"))
        UpdatePolicy(torch.device("cpu"), Optimization()).step(
            model, optimizer, monitor
        )
    event = read(tmp_path / "debug/health/warnings.jsonl")
    assert event["level"] == "ERROR" and event["step"] == 1 and event["epoch"] == 2


@pytest.mark.parametrize(
    "section,options",
    [
        ("health", {"interval_steps": 0}),
        ("health", {"module_gradients": 1}),
        ("model_probes", {"interval_epochs": 0}),
        ("model_probes", {"enabled": "true"}),
        ("model_probes", {"samples": 0}),
        ("model_probes", {"samples": 65}),
        ("activations", {"modules": []}),
        ("activations", {"samples": 65}),
        ("activations", {"interval_steps": 0}),
        ("module_updates", {"modules": [" "]}),
        ("module_updates", {"interval_steps": 0}),
        ("gradient_conflict", {"samples": 0}),
        ("gradient_conflict", {"interval_epochs": 0}),
        ("gradient_conflict", {"include_components": "yes"}),
        ("deep_probes", {"oracle_block": 0}),
        ("deep_probes", {"samples": 65}),
        ("prediction_preview", {"train_samples": 65}),
        ("prediction_preview", {"enabled": True, "val_samples": 0, "train_samples": 0}),
        (
            "prediction_preview",
            {"enabled": True, "save_html": False, "save_png": False},
        ),
        ("prediction_preview", {"error_multiplier": 0}),
    ],
)
def test_invalid_debug_settings(tmp_path, base, section, options):
    base["debug"] = {section: options}
    with pytest.raises(ValueError):
        load(tmp_path, base)
