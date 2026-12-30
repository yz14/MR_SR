"""Tiny, independent experiments. These tests never read the workspace's datasets."""

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from main import main
from scripts.sr import main as legacy_main
from src.config import load_config
from src.config.schema import editor_schema
from src.config.settings import PROJECT
from src.experiment import restore
from src.management import runner
from src.management.records import allocate, epoch_report
from src.models import MODELS
from src.training import TrainConfig


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_shipped_examples_and_schema():
    root = PROJECT / "configs"
    schema = read(root / "experiment.schema.json")
    assert schema["$defs"]["Model"]["properties"]["name"]["enum"] == sorted(MODELS)
    assert schema == editor_schema()
    combo = load_config(root / "IP-001/adamw_cosine.json").settings
    assert combo.optimization().scheduler["T_max"] == combo.training.epochs == 10
    assert combo.optimization().optimizer["name"] == "AdamW"
    base = load_config(root / "IP-001/baseline.json").settings
    raw = read(root / "IP-001/baseline.json")
    for key, values in base.model_dump().items():
        assert raw[key].keys() == values.keys()
    assert base.runtime.precision() == "fp32" and not base.runtime.deterministic
    assert base.optimization().scheduler == {"name": "none"}
    assert base.train_config() == TrainConfig(patch=64, noise_max=0.01)
    standard = load_config(root / "IP-001/standard.json").settings
    deep = load_config(root / "IP-001/deep.json").settings
    assert deep.train_config() == base.train_config()
    assert deep.optimization() == base.optimization()
    for key, value in standard.debug.model_dump().items():
        if key not in ("activations", "module_updates", "gradient_conflict", "deep_probes"):
            assert deep.debug.model_dump()[key] == value
    for key in ("activations", "module_updates", "gradient_conflict", "deep_probes"):
        assert not getattr(standard.debug, key).enabled
        assert raw["debug"][key] == getattr(base.debug, key).model_dump()
        assert getattr(deep.debug, key).enabled
    assert standard.train_config() == base.train_config()
    assert standard.optimization() == base.optimization()
    assert standard.model == base.model and standard.checkpoint == base.checkpoint
    for key in ("train_eval", "augmentation_stats", "lineage"):
        assert not getattr(base.debug, key).enabled
        assert getattr(standard.debug, key).enabled
    assert not any(base.debug.evaluation.model_dump().values())
    assert all(standard.debug.evaluation.model_dump().values())
    assert base.model.spec() == {"name": "ip001", "width": 32, "depth": 4}
    assert (
        load_config(root / "IP-001/no_noise.json").settings.augmentation.noise_max == 0
    )
    assert load_config(root / "IP-001/no_auxiliary.json").settings.loss.auxiliary == 0
    smoke = load_config(root / "smoke/ip001.json").settings
    assert smoke.data.datasets == ["IXI"] and smoke.train_config().central == 1
    assert smoke.preprocessing.patch_size == 16 and smoke.model.params.depth == 1
    scale4 = load_config(root / "IP-001/scale4.json").settings
    assert scale4.degradation.scale == [4, 4]
    direct = load_config(root / "baselines/direct.json").settings
    assert direct.model.name == "direct" and direct.model.params == base.model.params
    assert direct.data == base.data and direct.training == base.training
    assert direct.loss.auxiliary == 0


def test_index_metrics_come_from_same_selected_epoch(tmp_path):
    # The last epoch has better PSNR but worse foreground NRMSE.
    first = {"fg_nrmse": 0.1, "psnr_db": 30.0, "ssim": 0.9}
    last = {"fg_nrmse": 0.2, "psnr_db": 31.0, "ssim": 0.92}
    write(
        tmp_path / "training.json",
        {
            "details": {"best_epoch": 1, "parameters": 123},
            "epochs": [{"epoch": 1, "val": first}, {"epoch": 2, "val": last}],
        },
    )
    result = epoch_report(tmp_path, 1e-4)
    assert result == {
        "best_epoch": 1,
        "parameters": 123,
        "val_fg_nrmse": 0.1,
        "val_psnr_db": 30.0,
        "val_ssim": 0.9,
    }
    assert rows(tmp_path / "metrics.csv")[1]["val_psnr_db"] == "31.0"


def test_merge_paths_snapshot_and_defaults(base, tmp_path, monkeypatch):
    base["data"] = {"datasets": ["A", "B"], "modality": "T1"}
    base["training"] = {"epochs": 2, "tasks": ["xy"]}
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    parent = write(tmp_path / "parent.json", base)
    path = write(
        cfg / "overlay.json",
        {
            "extends": "../parent.json",
            "data": {"datasets": ["D"], "modality": None},
            "model": {"params": {"depth": 2}},
            "training": {"epochs": 3},
        },
    )
    monkeypatch.chdir(cfg)
    loaded = load_config(path, project=tmp_path)
    config = loaded.settings
    assert loaded.base == parent.read_bytes() and loaded.original == path.read_bytes()
    assert config.data.datasets == ["D"] and config.data.modality is None
    assert Path(config.data.datasets_root) == tmp_path / "datasets"
    assert config.model.spec() == {"name": "ip001", "width": 4, "depth": 2}
    assert config.train_config() == TrainConfig(
        epochs=3, dual_only=True, noise_max=0.01
    )
    with pytest.raises(ValueError, match="one level"):
        load_config(write(tmp_path / "nested.json", {"extends": "cfg/overlay.json"}))
    with pytest.raises(ValueError, match="itself"):
        load_config(write(path, {"extends": "overlay.json"}))


@pytest.mark.parametrize(
    ("section", "updates", "error"),
    [
        ("experiment", {"name": "../other"}, "name"),
        ("experiment", {"group": "NUL"}, "directory"),
        ("experiment", {"seed": True}, "seed"),
        ("data", {"datasets": ["A"]}, "exactly one"),
        ("data", {"manifest": None}, "exactly one"),
        ("training", {"epochs": "1"}, "epochs"),
        ("training", {"tasks": ["y"]}, "tasks"),
        ("model", {"name": "unregistered"}, "Unknown model"),
        ("model", {"params": {"depth": 0}}, "depth"),
        ("model", {"init_checkpoint": "weights.pt"}, "requires adaptive"),
        ("model", {"params": {"typo": 2}}, "typo"),
        ("optimizer", {"leanring_rate": 1e-4}, "leanring_rate"),
        ("optimizer", {"lr": 0}, "lr"),
        ("degradation", {"family": "M"}, "family"),
        ("degradation", {"scale": [2, 1]}, "scale"),
        ("degradation", {"random_scales": [2], "swap_axes": True}, "exclusive"),
        ("degradation", {"frequency_cutoff": 63}, "frequency_cutoff"),
        ("augmentation", {"noise_max": -1}, "noise_max"),
        ("augmentation", {"probability": 0.5}, "probability"),
        ("preprocessing", {"patch_size": 3}, "align"),
        ("augmentation", {"noise_probability": 1.01}, "noise_probability"),
        ("augmentation", {"noise_min": 0.02, "noise_max": 0.01}, "noise_min"),
        ("degradation", {"random_cutoff": [0.8, 0.6]}, "ordered"),
        ("degradation", {"random_cutoff": [0.8]}, "random_cutoff"),
        ("degradation", {"family": "B", "frequency_cutoff": 0.8}, "require family F"),
        ("degradation", {"family": "B", "random_cutoff": [0.7, 1]}, "require family F"),
        ("model", {"params": {"kernel_size": 4}}, "odd"),
        ("model", {"params": {"residual_scale": -0.1}}, "residual_scale"),
        ("training", {"gradient_clip": 0}, "gradient_clip"),
        ("runtime", {"mixed_precision": "fp16"}, "CUDA"),
        ("optimizer", {"betas": [1, 0.9]}, "betas"),
        ("optimizer", {"momentum": 0.5}, "SGD"),
        ("optimizer", {"name": "SGD", "nesterov": True}, "momentum"),
        ("optimizer", {"name": "SGD", "eps": 0.1}, "eps"),
        ("scheduler", {"name": "StepLR"}, "step_size"),
        ("scheduler", {"name": "none", "gamma": 0.1}, "gamma"),
        (
            "scheduler",
            {"name": "CosineAnnealingLR", "t_max": 2, "eta_min": 0.1},
            "eta_min",
        ),
        ("scheduler", {"name": "ReduceLROnPlateau", "min_lr": 0.1}, "min_lr"),
        ("checkpoint", {"save_interval": 0}, "save_interval"),
    ],
)
def test_strict_config(base, tmp_path, section, updates, error):
    base.setdefault(section, {}).update(updates)
    with pytest.raises(ValueError, match=error):
        load_config(write(tmp_path / "invalid.json", base))
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(
    "text", ['{"x":1,"x":2}', '{"a":NaN}', '{"a":1e999}', "[]", "{"]
)
def test_invalid_json(tmp_path, text):
    path = tmp_path / "broken.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="broken.json"):
        load_config(path)


def test_show_and_check_without_runs(tmp_path, base, capsys):
    path = write(tmp_path / "main.json", base)
    main(["--config", str(path), "--show"])
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["augmentation"]["noise_max"] == 0
    assert cfg["training"]["tasks"] == ["x", "y", "xy"]
    main(["--config", str(path), "--check"])
    assert "Check passed" in capsys.readouterr().out
    assert not (tmp_path / "runs").exists()
    for extra, error in [
        ({"runtime": {"device": "not_a_device"}}, "device"),
        ({"preprocessing": {"patch_size": 32}}, "exceeds"),
        ({"degradation": {"random_scales": [2, 3]}}, "incompatible"),
        ({"degradation": {"scale": [2, 3], "random_scales": [2]}}, "val #1"),
        ({"degradation": {"scale": [3, 2], "swap_axes": True}}, "train #1"),
    ]:
        with pytest.raises(ValueError, match=error):
            runner.execute(load_config(write(path, {**base, **extra})), check=True)
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("model", sorted(MODELS))
def test_all_registered_models_use_same_entry(model, tmp_path, base):
    base["model"]["name"] = model
    base["model"]["params"].update(kernel_size=5, residual_scale=0.2)
    base["training"] = {"tasks": ["xy"]}
    base["degradation"] = {"scale": [2, 4], "swap_axes": True}
    loaded = load_config(write(tmp_path / "model.json", base))
    assert loaded.settings.train_config().dual_only
    runner.execute(loaded, check=True)
    assert not (tmp_path / "runs").exists()


def test_real_kspace_preflight_rejects_block_means(tmp_path, base):
    folder = tmp_path / "raw"
    (folder / "kspace").mkdir(parents=True)
    (folder / "splits").mkdir()
    for i, split in enumerate(("train", "valid")):
        name = f"case{i}_T1.npy"
        np.save(folder / "kspace" / name, np.ones((2, 2, 16, 24), dtype="complex64"))
        (folder / "splits" / (split + ".txt")).write_text(f"kspace/{name} case{i}\n")
    base["data"] = {"datasets_root": str(tmp_path), "datasets": ["raw"]}
    path = write(tmp_path / "k.json", base)
    runner.execute(load_config(path), check=True)
    base["degradation"] = {"family": "B"}
    with pytest.raises(ValueError, match="requires family F"):
        runner.execute(load_config(write(path, base)), check=True)


@pytest.mark.parametrize("family", ["F", "B"])
def test_same_weights_as_legacy_and_replay(tmp_path, base, family):
    base["experiment"]["seed"] = 42
    base["training"] = {"batch_size": 2, "epochs": 2}
    base["optimizer"] = {"lr": 0.0002}
    base["loss"] = {"auxiliary": 0.25}
    base["degradation"] = {"family": family, "random_scales": [2, 4]}
    base["preprocessing"] = {"patch_size": 12}
    base["augmentation"] = {"noise_max": 0.005}
    parent = write(tmp_path / "parent.json", base)
    path = write(
        tmp_path / "managed.json",
        {"extends": "parent.json", "experiment": {"name": "same"}},
    )
    legacy = tmp_path / "legacy"
    legacy_main(
        [
            "train",
            "--manifest",
            base["data"]["manifest"],
            "--root",
            str(tmp_path),
            "--modality",
            "T1",
            "--model",
            "ip001",
            "--width",
            "4",
            "--depth",
            "1",
            "--epochs",
            "2",
            "--batch-size",
            "2",
            "--lr",
            "0.0002",
            "--seed",
            "42",
            "--family",
            family,
            "--train-scales",
            "2",
            "4",
            "--patch",
            "12",
            "--auxiliary",
            "0.25",
            "--noise-max",
            "0.005",
            "--out",
            str(legacy),
        ]
    )
    main(["--config", str(path)])
    root = Path(load_config(path).settings.experiment.output_root)
    (first,) = (root / "IP-001/same").iterdir()
    assert (first / "config.json").read_bytes() == path.read_bytes()
    assert (first / "config_base.json").read_bytes() == parent.read_bytes()
    assert "epoch=2" in (first / "training.log").read_text()
    assert read(first / "environment.json")["torch"] == str(torch.__version__)
    assert read(first / "splits.json")["val"]["patients"] == 1
    assert "patient-" not in (first / "splits.json").read_text()
    assert read(first / "status.json")["status"] == "completed"
    assert len(rows(first / "metrics.csv")) == 2
    # The resolved snapshot has no dependency on either original JSON file.
    write(parent, {})
    replay = runner.execute(load_config(first / "config_resolved.json"))
    assert replay != first and replay.parent == first.parent
    expected = read(legacy / "training.json")
    original, details = restore(legacy / "best.pt", "cpu")
    assert not (legacy / "last.pt").exists()
    for folder in (first, replay):
        assert (folder / "last.pt").exists()
        model, actual = restore(folder / "best.pt", "cpu")
        assert actual == details
        for key, tensor in original.state_dict().items():
            assert torch.equal(tensor, model.state_dict()[key])
        history = read(folder / "training.json")
        assert [e["loss"] for e in history["epochs"]] == [
            e["loss"] for e in expected["epochs"]
        ]
        for a, b in zip(history["epochs"], expected["epochs"]):
            for key in ("fg_nrmse", "psnr_db", "ssim"):
                assert a["val"][key] == b["val"][key]
    index = rows(root / "experiments.csv")
    assert len(index) == 2
    for row, directory in zip(index, [first, replay]):
        assert root / row["directory"] == directory
        assert row["random_scales"] == "2,4" and row["tasks"] == "x,y,xy"
        assert float(row["auxiliary"]) == 0.25 and float(row["noise_max"]) == 0.005
        assert int(row["best_epoch"]) == details["best_epoch"]
        assert (
            float(row["val_fg_nrmse"])
            == read(directory / "validation.json")["mean"]["fg_nrmse"]
        )


def test_organized_data_and_adaptive_warm_start(tmp_path, base):
    folder = tmp_path / "datasets" / "demo"
    (folder / "imgs").mkdir(parents=True)
    (folder / "splits").mkdir()
    for i, split in enumerate(["train", "valid"]):
        data = np.random.default_rng(i).random((24, 16, 2)).astype("f4")
        name = f"s{i}_T1.nii.gz"
        nib.save(nib.Nifti1Image(data, np.eye(4)), folder / "imgs" / name)
        (folder / "splits" / (split + ".txt")).write_text(f"imgs/{name} s{i}\n")
    base["data"] = {
        "datasets_root": str(folder.parent),
        "datasets": ["demo"],
        "central_slices": 1,
    }
    path = write(tmp_path / "a.json", base)
    run = runner.execute(load_config(path))
    assert read(run / "training.json")["details"]["train"]["noise_max"] == 0.01
    assert "demo/val" in read(run / "splits.json")["list_sha256"]
    base["model"].update(name="adaptive", init_checkpoint=str(run / "best.pt"))
    assert runner.execute(load_config(write(path, base)), check=True) is None
    base["degradation"] = {"scale": [4, 4]}
    with pytest.raises(ValueError, match="warm-start sampling"):
        runner.execute(load_config(write(path, base)), check=True)


def test_collision_and_failure_record(tmp_path, base, monkeypatch):
    loaded = load_config(write(tmp_path / "a.json", base))

    class Clock:
        @staticmethod
        def now():
            from datetime import datetime

            return datetime(2025, 1, 1)

    monkeypatch.setattr("src.management.records.datetime", Clock)
    path = allocate(loaded.settings)
    assert allocate(loaded.settings) != path

    def fail(*args):
        raise RuntimeError("test error")

    monkeypatch.setattr(runner, "fit", fail)
    with pytest.raises(RuntimeError, match="test error"):
        runner.execute(loaded)
    root = Path(loaded.settings.experiment.output_root)
    (entry,) = rows(root / "experiments.csv")
    assert entry["status"] == "failed" and not entry["best_epoch"]
    assert (
        read(root / entry["directory"] / "status.json")["error_type"] == "RuntimeError"
    )
