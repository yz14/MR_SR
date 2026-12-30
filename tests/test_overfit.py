"""Small-set diagnostics must be reproducible and isolated from validation."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from debug_support import load, read, rows, same_training, saved
from src.data.volumes import Case, intensity, load_volume
from src.diagnostics.overfit import fixed_batches
from src.management.runner import execute
from src.operators import Sampling
from src.training import TrainConfig


def experiment(base):
    base["experiment"]["mode"] = "overfit"
    base["data"]["prefetch"] = True
    base.update(
        overfit={"cases": 1, "steps": 5, "interval_steps": 2, "slices_per_case": 3},
        training={"epochs": 123, "batch_size": 2},
        degradation={"random_scales": [2, 4], "random_cutoff": [0.8, 0.9]},
        augmentation={"rotate90_probability": 1.0, "noise_min": 0.02, "noise_max": 0.03},
        preprocessing={"patch_size": 8, "degradation_device": "model"},
        optimizer={"lr": 0.001},
        scheduler={"name": "StepLR", "step_size": 3},
        checkpoint={"save_interval": 2},
    )
    return base


def test_only_fixed_train_samples_with_debug_and_resume(tmp_path, base):
    np.save(tmp_path / "0.npy", np.random.default_rng(2).random((5, 16, 24), dtype="f4"))
    # Any attempt to load val/test must fail.
    (tmp_path / "1.npy").write_bytes(b"holdout")
    experiment(base)
    cfg = load(tmp_path, base)
    assert execute(cfg, check=True) is None
    assert not (tmp_path / "runs").exists()
    plain = execute(cfg)
    assert not (plain / "debug").exists() and not (plain / "overfit/predictions").exists()

    base["debug"] = {
        "input_pairs": 3,
        "lineage": {"enabled": True},
        "train_eval": {"enabled": True},
        "augmentation_stats": {"enabled": True},
        "evaluation": {"baseline": True, "per_patient": True},
        "health": {"enabled": True, "interval_steps": 1},
        "model_probes": {"enabled": True},
        "deep_probes": {"enabled": True},
        "activations": {"enabled": True, "interval_steps": 2},
        "module_updates": {"enabled": True, "interval_steps": 2},
        "gradient_conflict": {"enabled": True, "interval_steps": 2},
        "prediction_preview": {"enabled": True, "train_samples": 3, "fixed_samples": False},
    }
    run = execute(load(tmp_path, base))
    resolved = read(run / "config_resolved.json")
    assert resolved["data"]["central_slices"] == 3 and not resolved["data"]["prefetch"]
    assert not any(resolved["augmentation"].values())
    assert resolved["training"]["epochs"] == 5
    assert resolved["preprocessing"]["degradation_device"] == "cpu"
    assert (
        resolved["degradation"]["random_scales"] == []
        and resolved["degradation"]["random_cutoff"] is None
    )
    assert not resolved["debug"]["model_probes"]["enabled"]
    assert not resolved["debug"]["deep_probes"]["enabled"]
    assert not (run / "debug/deep_probes").exists()
    assert not resolved["debug"]["train_eval"]["enabled"]
    assert not resolved["debug"]["augmentation_stats"]["enabled"]
    assert not any(resolved["debug"]["evaluation"].values())
    assert not (run / "debug/evaluation").exists()
    assert resolved["debug"]["prediction_preview"]["fixed_samples"]
    assert resolved["debug"]["prediction_preview"]["val_samples"] == 0
    assert read(run / "status.json")["status"] == "completed"
    assert set(read(run / "splits.json")) == {"train", "list_sha256"}
    assert not (run / "debug/probes").exists() and not (run / "training.json").exists()
    assert not (run / "validation.json").exists() and not (run / "best.pt").exists()
    assert not list(tmp_path.rglob("experiments.csv"))

    root = run / "overfit"
    same_training(plain / "overfit", root)
    metrics = rows(root / "metrics.csv")
    assert [i["step"] for i in metrics] == ["0", "2", "4", "5"]
    assert len({i["base_mae"] for i in metrics}) == 1
    summary = read(root / "summary.json")
    assert summary["cases"] == 1 and summary["slices"] == 3 and summary["improved"]
    assert summary["initial"]["loss"] > summary["final"]["loss"]
    assert summary["beats_input"] == (summary["final"]["mae_improvement"] > 0)
    assert summary["best_step"] == saved(root / "best.pt")["details"]["best_epoch"]
    assert saved(root / "last.pt")["signature"]["mode"] == "overfit"
    health = rows(run / "debug/health/steps.csv")
    assert len(health) == 5
    assert float(health[0]["loss_total"]) == pytest.approx(summary["initial"]["loss"])
    assert float(health[0]["prediction_mae"]) == pytest.approx(summary["initial"]["sr_mae"])
    assert float(health[0]["input_mae"]) == pytest.approx(summary["initial"]["base_mae"])
    gallery = root / "predictions"
    samples = read(gallery / "samples.json")
    assert samples["train"] == read(run / "input_preview.json")["pairs"] and "val" not in samples
    for pair in samples["train"]:
        assert pair["geometry"] == [] and pair["noise_sigma"] == 0
        assert pair["crop_xy"] == [8, 4] and pair["slice"] in (1, 2, 3)
    assert (gallery / "index.html").is_file() and (gallery / "train/step_0000.png").is_file()

    base["checkpoint"]["resume_from"] = str(root / "epoch_0002.pt")
    resumed = execute(load(tmp_path, base)) / "overfit"
    same_training(root, resumed)
    for name in ("activations", "module_updates", "gradient_conflict"):
        summary_rows = rows(run / f"debug/{name}/summary.csv")
        steps = ["1", "2", "4", "5"] if name == "gradient_conflict" else ["1", "2", "4"]
        assert [r["step"] for r in summary_rows] == steps
        assert rows(resumed.parent / f"debug/{name}/summary.csv") == summary_rows[2:]
        assert [r["step"] for r in rows(resumed.parent / f"debug/history/{name}.csv")] == steps
    trace = read(resumed.parent / "lineage.json")
    assert trace["unit"] == "step" and trace["parent"]["linked"]
    assert [r["step"] for r in rows(resumed.parent / "debug/history/overfit.csv")] == [
        "0",
        "2",
        "4",
        "5",
    ]
    assert rows(resumed / "metrics.csv") == metrics[1:]
    assert read(resumed / "summary.json") == dict(summary, resumed_step=2)
    for name in ("samples.json", "train/step_0005.png", "step_0005.json"):
        assert (gallery / name).read_bytes() == (resumed / "predictions" / name).read_bytes()


def test_resume_rejects_both_mode_changes(tmp_path, base):
    formal = execute(load(tmp_path, base))
    base["experiment"]["mode"] = "overfit"
    base["overfit"] = {"steps": 2}
    overfit = execute(load(tmp_path, base))
    base["checkpoint"] = {"resume_from": str(formal / "last.pt")}
    with pytest.raises(ValueError, match="Incompatible resume_from mode: train -> overfit"):
        execute(load(tmp_path, base), check=True)
    base["experiment"]["mode"] = "train"
    base["training"] = {"epochs": 3}
    base["checkpoint"]["resume_from"] = str(overfit / "overfit/last.pt")
    with pytest.raises(ValueError, match="Incompatible resume_from mode: overfit -> train"):
        execute(load(tmp_path, base), check=True)


@pytest.mark.parametrize(
    "device,precision",
    [
        ("cpu", "bf16"),
        pytest.param(
            "cuda:0",
            True,
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
        ),
    ],
)
def test_extend_steps_with_amp_and_different_debug(tmp_path, base, device, precision):
    experiment(base)
    base["runtime"] = {"device": device, "mixed_precision": precision}
    base["training"]["tasks"] = ["xy"]
    base["scheduler"] = {"name": "ReduceLROnPlateau", "patience": 1}
    expected = execute(load(tmp_path, base)) / "overfit"
    base["overfit"]["steps"] = 2
    assert execute(load(tmp_path, base), check=True) is None
    first = execute(load(tmp_path, base)) / "overfit"
    base["checkpoint"]["resume_from"] = str(first / "last.pt")
    with pytest.raises(ValueError, match="overfit.steps"):
        execute(load(tmp_path, base), check=True)
    base["overfit"].update(steps=5, interval_steps=1)
    base["debug"] = {"health": {"enabled": True}, "prediction_preview": {"enabled": True}}
    continued = execute(load(tmp_path, base)) / "overfit"
    same_training(expected, continued)
    assert read(continued / "summary.json") == dict(read(expected / "summary.json"), resumed_step=2)


@pytest.mark.parametrize(
    "op,raw",
    [(Sampling("B", 2, 2), False), (Sampling("F", 2, 2, cutoff=0.8), False), (Sampling("F"), True)],
)
def test_projection_normalization_and_crop_order(tmp_path, op, raw):
    path = tmp_path / "src.npy"
    if raw:
        np.save(path, torch.randn(3, 2, 16, 24, dtype=torch.complex64).numpy())
        case = Case("p", "train", "T1", path, "kspace", kspace_path=path)
    else:
        np.save(path, torch.rand(3, 16, 24).numpy())
        case = Case("p", "train", "T1", path, "npy")
    cfg = TrainConfig(central=2, patch=8, dual_only=True, batch_size=2, auxiliary=0.1)
    (fixed,) = fixed_batches([case], op, cfg)
    vol = load_volume(case, 2)
    low = vol.observe(op)
    hr = vol.images / intensity(low)
    assert torch.equal(fixed.base, op.lift(low / intensity(low))[..., 4:12, 8:16])
    assert torch.equal(fixed.ref, hr[..., 4:12, 8:16])
    if raw:
        assert fixed.targets is None
    else:
        for ref, expected in zip(fixed.targets, op.bands(hr), strict=True):
            assert torch.equal(ref, expected[..., 4:12, 8:16])
    with pytest.raises(ValueError, match="restricted"):
        fixed_batches([replace(case, split="val")], op, cfg)


def test_other_architecture_and_train_only_manifest(tmp_path, base):
    path = tmp_path / "cases.csv"
    path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:2]))
    base["model"]["name"] = "direct"
    base["experiment"]["mode"] = "overfit"
    base["overfit"] = {"steps": 1}
    run = execute(load(tmp_path, base))
    assert "corner_rms" not in read(run / "overfit/summary.json")["final"]
    base["overfit"]["cases"] = 2
    with pytest.raises(ValueError, match="overfit.cases"):
        execute(load(tmp_path, base), check=True)


@pytest.mark.parametrize(
    "invalid",
    [
        {"overfit": {"steps": True}},
        {"overfit": {"interval_steps": 0}},
        {"overfit": {"cases": -1}},
        {"overfit": {"slices_per_case": 0}},
        {"debug": {"prediction_preview": {"enabled": True, "train_samples": 0}}},
    ],
)
def test_invalid_overfit(tmp_path, base, invalid):
    experiment(base).update(invalid)
    with pytest.raises(ValueError):
        load(tmp_path, base)
